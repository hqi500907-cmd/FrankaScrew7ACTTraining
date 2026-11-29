"""七号螺丝 ACT 训练入口 | 中文注释版。

主要功能：按任务阶段抽取数据窗口，再调用 LeRobot 的 ACT 训练循环。
符号说明：[可改] 表示实验参数，[输入] 表示读取的数据，[输出] 表示生成的文件。
使用示例：用 LeRobot 环境运行本文件。启动命令和本次实际配置见配套 PDF。
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.scripts import lerobot_train

from lerobot.utils.train_utils import update_last_checkpoint as update_symlink


# [可改] 基础阶段抽样。三个首次接近子段合计 57%。
# 四套字典各自相加必须等于 1。字典顺序须与 sample_indices 的掩码顺序一致。
PROBABILITIES = {
    "starting_motion": 0.16,
    "approach": 0.23,
    "final_approach_and_grasp": 0.18,
    "unscrewing": 0.31,
    "carry_and_place": 0.12,
}
# [可改] 启用 --focus-regrasp 时用这套比例，闭爪前后合计 67%。
REGRASP_PROBABILITIES = {
    "starting_motion": 0.06,
    "approach": 0.07,
    "final_approach_and_grasp": 0.08,
    "regrasp_final_approach": 0.28,
    "regrasp_close_and_turn": 0.39,
    "other_unscrewing": 0.08,
    "carry_and_place": 0.04,
}
# [可改] 拆卸模型的最终续训比例。提供新增示范起始编号时启用。
# 三个含 regrasp 的项合计 59%，其中 terminal_regrasp 负责旋出末段。
RECOVERY_PROBABILITIES = {
    "starting_motion": 0.06,
    "approach": 0.06,
    "final_approach_and_grasp": 0.08,
    "regrasp_final_approach": 0.18,
    "regrasp_close_and_turn": 0.22,
    "terminal_regrasp": 0.19,
    "other_unscrewing": 0.06,
    "carry_and_place": 0.15,
}
# [可改] 放置专训比例。other 为 0，表示其余帧不作为窗口起点。
PLACEMENT_PROBABILITIES = {
    "final_thread_motion": 0.12,
    "carry_clear": 0.28,
    "early_transport": 0.27,
    "place_and_release": 0.33,
    "other": 0.0,
}


def regrasp_windows(episode, frame, phase, actions, fps):
    """用录制的单指开度指令定位松爪和再次闭爪，切出闭爪前后窗口。

    Args:
        episode: 各行的示范编号。
        frame: 各行在该示范内的帧号。
        phase: 录制脚本写入的原任务阶段。
        actions: 九维关节位置目标，最后两项是手指开度（米）。
        fps: 示范采样帧率。
    Returns:
        tuple: 闭爪前和闭爪后窗口的逐帧布尔掩码，以及各示范的换手次数。
    Raises:
        ValueError: 某条示范缺少完整的松爪再闭爪事件。
    """
    approaching = np.zeros(len(frame), dtype=bool)
    closing = np.zeros(len(frame), dtype=bool)
    # [可改] 窗口长度以秒定义。20 Hz 时对应闭爪前 15 帧、闭爪后 18 帧。
    before = round(0.75 * fps)
    after = round(0.9 * fps)
    counts = {}
    for episode_id in np.unique(episode):
        indices = np.flatnonzero((episode == episode_id) & (phase == 1))
        indices = indices[np.argsort(frame[indices])]
        # [输入] 第 8、9 个动作分量是两根手指各自的开度目标，这里取平均。
        widths = actions[indices, 7:9].mean(axis=1)
        opened_at = None
        count = 0
        for index, width in enumerate(widths):
            # [可改] 平均单指开度超过 14 mm 记作松爪，随后低于 9 mm 记作重新闭爪。
            if opened_at is None and width > 0.014:
                opened_at = index
            elif opened_at is not None and width < 0.009:
                approaching[indices[max(opened_at, index - before):index]] = True
                closing[indices[index:index + after]] = True
                opened_at = None
                count += 1
        if not count or opened_at is not None:
            raise ValueError(f"Incomplete regrasp events in episode {episode_id}.")
        counts[str(int(episode_id))] = count
    return approaching, closing, counts


def sample_indices(dataset, total, seed, manifest, *, focus_regrasp=False, recovery_from_episode=None,
                   focus_placement=False):
    """构造本轮的抽样顺序。阶段信息只用于挑选训练帧。

    Args:
        dataset: 加载好的 LeRobot 训练数据集。
        total: 本轮训练需要的样本窗口总数。
        seed: 抽样复现种子。
        manifest: 保存抽样数量和源示范覆盖的文件。
        focus_regrasp: 为真时单独抽样换手末段、闭爪和下一段旋转。
        recovery_from_episode: 合并数据中第一条新增纠偏示范编号。为空时沿用原抽样配置。
        focus_placement: 为真时训练负责最后几帧旋出、带离和放地的专用策略。
    Returns:
        list[int]: 对应数据集行号的有放回抽样顺序。
    Raises:
        ValueError: 任一训练阶段缺失，或接近阶段不足以切出首尾窗口。
    """
    # [输入] 采样器只检查示范编号、帧号、阶段和必要的动作列。
    # 双相机图像与窗口内的动作目标随后由 LeRobot DataLoader 读取。
    columns = ["episode_index", "frame_index", "phase_id"]
    if focus_regrasp and not focus_placement:
        columns.append("action")
    table = dataset.hf_dataset.with_format("numpy", columns=columns)[:]
    episode = np.asarray(table["episode_index"], dtype=int).reshape(-1)
    frame = np.asarray(table["frame_index"], dtype=int).reshape(-1)
    phase = np.asarray(table["phase_id"], dtype=int).reshape(-1)
    # [可改] 用首次接近的首尾各 2 秒划分起步、接近途中和末端对准。
    edge = int(2 * dataset.fps)
    first_phase = phase == 0
    last_approach_frame = np.full(episode.max() + 1, -1)
    np.maximum.at(last_approach_frame, episode[first_phase], frame[first_phase])
    if np.any(last_approach_frame[np.unique(episode)] < 2 * edge):
        raise ValueError("The approach phase is too short for the two training windows.")
    final = first_phase & (frame > last_approach_frame[episode] - edge)
    start = first_phase & (frame < edge)
    masks = [start, first_phase & ~start & ~final, final]
    probabilities = PROBABILITIES
    events = {}
    if focus_placement:
        last_turn = np.full(episode.max() + 1, -1)
        first_place = np.full(episode.max() + 1, frame.max() + 1)
        np.maximum.at(last_turn, episode[phase == 1], frame[phase == 1])
        np.minimum.at(first_place, episode[phase == 3], frame[phase == 3])
        # [可改] 放置专训含旋出最后约 0.3 秒、带离、放置前 2 秒和其余放置帧。
        finish = (phase == 1) & (frame >= last_turn[episode] - round(0.3 * dataset.fps))
        carry = phase == 2
        early = (phase == 3) & (frame < first_place[episode] + round(2 * dataset.fps))
        place = (phase == 3) & ~early
        masks = [finish, carry, early, place, ~(finish | carry | early | place)]
        probabilities = PLACEMENT_PROBABILITIES
    elif focus_regrasp:
        before, after, events = regrasp_windows(episode, frame, phase, np.asarray(table["action"]), dataset.fps)
        turning = (phase == 1) & ~before & ~after
        if recovery_from_episode is not None:
            first_turn = np.full(episode.max() + 1, frame.max() + 1)
            last_turn = np.full(episode.max() + 1, -1)
            unscrewing = phase == 1
            np.minimum.at(first_turn, episode[unscrewing], frame[unscrewing])
            np.maximum.at(last_turn, episode[unscrewing], frame[unscrewing])
            # [可改] 将每条示范旋出区间的最后 20% 按时间单独标为末段。
            terminal = frame >= (first_turn + 0.8 * (last_turn - first_turn))[episode]
            masks.extend((before & ~terminal, after & ~terminal, (before | after) & terminal, turning))
            probabilities = RECOVERY_PROBABILITIES
        else:
            masks.extend((before, after, turning))
            probabilities = REGRASP_PROBABILITIES
    else:
        masks.append(phase == 1)
    if not focus_placement:
        masks.append(np.isin(phase, (2, 3)))
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Unexpected or overlapping phase labels.")

    rng = np.random.default_rng(seed)
    # 先按比例选阶段，再在阶段内有放回地选示范帧。同一帧可以再次抽到。
    groups = rng.choice(len(masks), size=total, p=list(probabilities.values()))
    samples = np.empty(total, dtype=np.int64)
    counts = {}
    for group, (name, mask) in enumerate(zip(probabilities, masks, strict=True)):
        pool = np.flatnonzero(mask)
        size = int(np.count_nonzero(groups == group))
        if not len(pool):
            raise ValueError(f"Empty training group: {name}")
        slots = np.flatnonzero(groups == group)
        counts[name] = {"available_frames": len(pool), "sampled_windows": size}
        if recovery_from_episode is not None and ("regrasp" in name or name == "carry_and_place"):
            # 纠偏视频条数少，显式给这些新轨迹足够抽样，避免被重复的旧窗口稀释。
            extra = pool[episode[pool] >= recovery_from_episode]
            original = pool[episode[pool] < recovery_from_episode]
            if not len(extra) or not len(original):
                raise ValueError(f"Both original and recovery demonstrations are required for {name}.")
            rng.shuffle(slots)
            # [可改] 拆卸续训时，换手相关组及带离放置组各约 65% 的抽样来自新纠偏示范。
            n_extra = round(0.65 * size)
            samples[slots[:n_extra]] = rng.choice(extra, size=n_extra, replace=True)
            samples[slots[n_extra:]] = rng.choice(original, size=size - n_extra, replace=True)
            counts[name]["recovery_windows"] = n_extra
        else:
            samples[slots] = rng.choice(pool, size=size, replace=True)
    coverage = np.unique(episode[samples], return_counts=True)
    # [输出] 抽样清单写入阶段次数、示范覆盖率和换手事件数。
    # 这里记录的是训练前生成的索引计划。中断时实际执行的步数看训练日志。
    result = {"seed": seed, "total_sampled_windows": total, "groups": counts,
              "episodes": {str(int(index)): int(count) for index, count in zip(*coverage, strict=True)}}
    if events:
        result["regrasps_per_episode"] = events
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logging.info("Phase sampling: %s", counts)
    logging.info("Sampled episodes: %d of %d", len(coverage[0]), len(np.unique(episode)))
    if events:
        logging.info("Detected %d regrasp events across %d episodes", sum(events.values()), len(events))
    return samples.tolist()


def main():
    """给原训练入口提供阶段采样，保留其模型、优化器和检查点处理。"""
    parser = argparse.ArgumentParser(add_help=False)
    # [可改] 本脚本接收下面五项。其余选项，如 --steps 和 --dataset.root，交回 LeRobot。
    # --additional-steps 是本轮新增步数。--recovery-from-episode 是新示范的首个编号。
    parser.add_argument("--sampling-manifest", type=Path, required=True)
    parser.add_argument("--additional-steps", type=int, required=True)
    parser.add_argument("--focus-regrasp", action="store_true")
    parser.add_argument("--recovery-from-episode", type=int)
    parser.add_argument("--focus-placement", action="store_true")
    args, train_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *train_args]

    def create_loader(dataset, **kwargs):
        """用分段抽样替换当前训练入口的随机洗牌。"""
        # [可改] 计划窗口数 = 本轮新增训练步数 × 每步的 batch_size。
        total = args.additional_steps * kwargs["batch_size"]
        if total <= 0:
            raise ValueError("Expected a positive number of training windows.")
        # [可改] 阶段抽样用的随机种子，与 LeRobot 配置中的训练 seed 分开。
        seed = 641617 if args.focus_regrasp else 20261115
        kwargs["sampler"] = sample_indices(dataset, total, seed, args.sampling_manifest,
                                            focus_regrasp=args.focus_regrasp or args.recovery_from_episode is not None,
                                            recovery_from_episode=args.recovery_from_episode,
                                            focus_placement=args.focus_placement)
        # 索引已经随机生成，关闭 DataLoader 的额外洗牌。
        kwargs["shuffle"] = False
        return torch.utils.data.DataLoader(dataset, **kwargs)

    # 仅替换 LeRobot 训练模块内的加载入口，其他库仍看到原始 PyTorch。
    data = SimpleNamespace(**(vars(torch.utils.data) | {"DataLoader": create_loader}))
    utils = SimpleNamespace(**(vars(torch.utils) | {"data": data}))
    lerobot_train.torch = SimpleNamespace(**(vars(torch) | {"utils": utils}))
    lerobot_train.update_last_checkpoint = update_last_checkpoint
    # [输出] LeRobot 负责归一化、ACT 前向、动作损失、参数更新和检查点保存。
    lerobot_train.main()


# [输出] Windows 创建 last 链接报 1314 时，改写 last_checkpoint.txt。
# 配置、权重和训练状态仍由 LeRobot 存在同一个编号检查点里。
def update_last_checkpoint(checkpoint_dir):
    """优先使用 LeRobot 的链接，遇到 Windows 权限限制时记录实际路径。

    Args:
        checkpoint_dir: LeRobot 已经成功写完的检查点目录。
    Raises:
        OSError: 更新链接时出现与 Windows 权限限制无关的错误。
    """
    try:
        update_symlink(checkpoint_dir)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pointer = checkpoint_dir.parent / "last_checkpoint.txt"
        temporary = pointer.with_suffix(".tmp")
        temporary.write_text(checkpoint_dir.name + "\n", encoding="utf-8")
        temporary.replace(pointer)
        logging.info("Latest checkpoint: %s", checkpoint_dir)


if __name__ == "__main__":
    main()
