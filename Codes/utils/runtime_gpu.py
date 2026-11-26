import gc
import os
import subprocess
import sys
from typing import Callable, List, Optional, Tuple

import torch

# Llama-2-7B fp16 权重大约占 14GiB。只按这个门槛选卡，DPO 的激活会在 16GiB 空闲时 OOM。
_DEFAULT_GENERATOR_MIN_FREE_GIB = 14.0
# 7B fp16 DPO（batch=1、LoRA）在 24GB 卡上需要权重大小之外的余量。16GiB 空闲会在前几步撑满。
_DEFAULT_DPO_MIN_FREE_GIB = 20.0
# 分卡优先只在两张卡空闲差距不超过这个值时生效；差距更大时用更空的那张。
_DEFAULT_SPLIT_FREE_SLACK_GIB = 2.0
# 双卡模式下检测器 / RoBERTa 侧大致所需空闲显存（GiB）
_DEFAULT_OTHER_MIN_FREE_GIB = 4.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _gib_to_bytes(gib: float) -> int:
    return int(gib * (1024**3))


def parse_cuda_index(device: Optional[str]) -> Optional[int]:
    if not isinstance(device, str) or not device.startswith("cuda:"):
        return None
    try:
        return int(device.split(":", 1)[1])
    except (ValueError, IndexError):
        return None


def query_visible_gpu_memory() -> List[Tuple[int, int, int]]:
    """
    返回可见逻辑 GPU 的显存快照：[(idx, free_bytes, total_bytes), ...]。
    优先 torch.cuda.mem_get_info；失败时回退 nvidia-smi。
    """
    if not torch.cuda.is_available():
        return []

    rows: List[Tuple[int, int, int]] = []
    n = int(torch.cuda.device_count())
    for i in range(n):
        try:
            free_b, total_b = torch.cuda.mem_get_info(i)
            rows.append((i, int(free_b), int(total_b)))
            continue
        except Exception:
            pass

    if rows:
        return rows

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
        )
        for line in out.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                idx = int(parts[0])
                free_mib = int(parts[1])
                total_mib = int(parts[2])
                rows.append((idx, free_mib * 1024 * 1024, total_mib * 1024 * 1024))
            except ValueError:
                continue
    except Exception:
        pass

    rows.sort(key=lambda x: x[0])
    return rows


def _format_gpu_snapshot(rows: List[Tuple[int, int, int]]) -> str:
    if not rows:
        return "(无 CUDA 设备)"
    parts = []
    for idx, free_b, total_b in rows:
        parts.append(
            f"cuda:{idx} free={free_b / (1024**3):.2f}GB/{total_b / (1024**3):.2f}GB"
        )
    return ", ".join(parts)


def _rank_gpus_by_free_memory(
    rows: List[Tuple[int, int, int]],
) -> List[Tuple[int, int, int]]:
    return sorted(rows, key=lambda x: x[1], reverse=True)


def cuda_device_free_bytes(device: Optional[str]) -> int:
    idx = parse_cuda_index(device)
    if idx is None:
        return 0
    for gpu_idx, free_b, _total_b in query_visible_gpu_memory():
        if gpu_idx == idx:
            return int(free_b)
    return 0


def log_gpu_processes(prefix: str = "[GPU]") -> None:
    """打印当前计算进程占用的显存。查询失败时不中断训练。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader",
            ],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"{prefix} 无法读取 nvidia-smi 进程列表: {exc}", flush=True)
        return
    text = out.strip() or "(无计算进程)"
    print(f"{prefix} 当前 GPU 计算进程: {text.replace(chr(10), ' | ')}", flush=True)


def pick_generator_device_for_llm(
    other_device: Optional[str] = None,
    generator_min_free_gib: Optional[float] = None,
) -> str:
    """
    为 7B 加载 / DPO 训练挑选当前最合适的 generator 设备。

    空闲显存达到门槛的卡里，默认用最空的一张。只有另一张卡也够用、
    而且空闲差距不超过 SALF_SPLIT_FREE_SLACK_GIB 时，才优先避开 other_device。
    不能因为“想和检测器分卡”把 7B 放到只比门槛高一点点的卡上。
    """
    gen_min = _gib_to_bytes(
        generator_min_free_gib
        if generator_min_free_gib is not None
        else _env_float("SALF_DPO_MIN_FREE_GIB", _DEFAULT_DPO_MIN_FREE_GIB)
    )
    slack = _gib_to_bytes(_env_float("SALF_SPLIT_FREE_SLACK_GIB", _DEFAULT_SPLIT_FREE_SLACK_GIB))
    rows = query_visible_gpu_memory()
    if not rows:
        return "cpu"

    ranked = _rank_gpus_by_free_memory(rows)
    other_idx = parse_cuda_index(other_device)
    qualified = [r for r in ranked if r[1] >= gen_min]

    chosen_idx: Optional[int] = None
    if qualified:
        best_idx, best_free = qualified[0][0], qualified[0][1]
        split_candidates = [r for r in qualified if other_idx is None or r[0] != other_idx]
        if split_candidates and best_free - split_candidates[0][1] <= slack:
            chosen_idx = split_candidates[0][0]
            if chosen_idx != best_idx:
                print(
                    f"[GPU] 分卡：cuda:{chosen_idx} 与最空闲 cuda:{best_idx} 差距不超过 "
                    f"{slack / (1024**3):.1f}GiB，7B 避开 other_device={other_device}",
                    flush=True,
                )
        else:
            chosen_idx = best_idx
            if split_candidates and split_candidates[0][0] != best_idx:
                print(
                    f"[GPU] cuda:{split_candidates[0][0]} 虽可避开 {other_device}，"
                    f"但空闲比 cuda:{best_idx} 少 {(best_free - split_candidates[0][1]) / (1024**3):.2f}GiB，"
                    f"DPO 改用更空闲的卡",
                    flush=True,
                )
    else:
        chosen_idx = ranked[0][0]
        print(
            f"[GPU] 警告：无 GPU 空闲显存 >= {gen_min / (1024**3):.1f}GiB，"
            f"回退使用当前最空闲 cuda:{chosen_idx}。快照: {_format_gpu_snapshot(rows)}",
            flush=True,
        )

    device = f"cuda:{chosen_idx}"
    free_b = next((fb for idx, fb, _ in rows if idx == chosen_idx), 0)
    print(
        f"[GPU] LLM/DPO 选用 {device}（free={free_b / (1024**3):.2f}GB，"
        f"other_device={other_device or 'n/a'}）",
        flush=True,
    )
    return device


def configure_devices(
    generator_min_free_gib: Optional[float] = None,
    other_min_free_gib: Optional[float] = None,
) -> Tuple[str, str]:
    """
    根据当前可见 GPU 空闲显存返回 (generator_device, other_device)。

    - 双卡且两张卡都够用时：7B → 更空的那张，检测器/RoBERTa → 次空那张。
    - 仅一张卡够用时：全部走最空的那张（单卡顺序执行）。
    - 不固定 cuda:0 / cuda:1，每次按实时空闲显存决定。
    """
    if not torch.cuda.is_available():
        return "cpu", "cpu"

    gen_min = _gib_to_bytes(
        generator_min_free_gib
        if generator_min_free_gib is not None
        else _env_float("SALF_GENERATOR_MIN_FREE_GIB", _DEFAULT_GENERATOR_MIN_FREE_GIB)
    )
    oth_min = _gib_to_bytes(
        other_min_free_gib
        if other_min_free_gib is not None
        else _env_float("SALF_OTHER_MIN_FREE_GIB", _DEFAULT_OTHER_MIN_FREE_GIB)
    )

    rows = query_visible_gpu_memory()
    n = len(rows)
    if n <= 0:
        return "cpu", "cpu"
    if n == 1:
        idx = rows[0][0]
        dev = f"cuda:{idx}"
        print(
            f"[GPU] 单卡模式: generator/other → {dev} | {_format_gpu_snapshot(rows)}",
            flush=True,
        )
        return dev, dev

    ranked = _rank_gpus_by_free_memory(rows)
    best_idx, best_free, best_total = ranked[0]
    second_idx, second_free, second_total = ranked[1]

    if best_free >= gen_min and second_free >= oth_min:
        generator_device = f"cuda:{best_idx}"
        other_device = f"cuda:{second_idx}"
        mode = "双卡"
    elif best_free >= gen_min:
        generator_device = f"cuda:{best_idx}"
        other_device = f"cuda:{best_idx}"
        mode = "单卡（仅最空闲卡满足 7B 显存）"
    else:
        generator_device = f"cuda:{best_idx}"
        other_device = f"cuda:{best_idx}"
        mode = "单卡（显存紧张，强制用最空闲卡）"
        print(
            f"[GPU] 警告：无 GPU 空闲显存 >= {gen_min / (1024**3):.1f}GiB；"
            f"仍绑定 {generator_device}。快照: {_format_gpu_snapshot(rows)}",
            flush=True,
        )

    print(
        f"[GPU] {mode}: generator={generator_device}, other={other_device} | "
        f"{_format_gpu_snapshot(rows)}",
        flush=True,
    )
    return generator_device, other_device


def fallback_rewrite_gpu_ids() -> list[int]:
    if not torch.cuda.is_available():
        return [0]
    n = int(torch.cuda.device_count())
    if n <= 0:
        return [0]
    return list(range(n))


def apply_rewrite_gpu_cap(gpu_ids: list[int]) -> list[int]:
    if not gpu_ids:
        return gpu_ids
    cap = os.environ.get("REWRITE_MAX_PARALLEL_GPUS", "").strip()
    if cap.isdigit():
        c = int(cap)
        if c > 0:
            return gpu_ids[: min(c, len(gpu_ids))]
    return gpu_ids


def _rewrite_gpu_candidates(
    free_gpus: List[int],
    generator_device: str,
) -> List[int]:
    """Rewrite 优先用 generator 所在卡；显存不足则改用最空闲且够用的卡。"""
    gen_min = _gib_to_bytes(_env_float("SALF_GENERATOR_MIN_FREE_GIB", _DEFAULT_GENERATOR_MIN_FREE_GIB))
    rows = query_visible_gpu_memory()
    free_set = set(free_gpus)
    mem_map = {idx: free_b for idx, free_b, _ in rows}

    gen_idx = parse_cuda_index(generator_device)
    if gen_idx is not None and gen_idx in free_set and mem_map.get(gen_idx, 0) >= gen_min:
        return [gen_idx]

    ranked = sorted(
        (idx for idx in free_gpus if mem_map.get(idx, 0) >= gen_min),
        key=lambda i: mem_map.get(i, 0),
        reverse=True,
    )
    if ranked:
        return [ranked[0]]

    if free_gpus:
        return [max(free_gpus, key=lambda i: mem_map.get(i, 0))]
    return [0]


def choose_rewrite_gpu_ids(
    get_free_gpus_func: Callable[[], list[int]],
    generator_device: str,
) -> list[int]:
    free_gpus = get_free_gpus_func()
    print(f"Free GPUs found: {free_gpus}")
    if len(free_gpus) == 0:
        free_gpus = fallback_rewrite_gpu_ids()
        print(f"⚠️  No free GPUs detected by nvidia-smi，改用逻辑 GPU {free_gpus}（单卡为 [0]）")

    free_gpus = apply_rewrite_gpu_cap(free_gpus)
    if not free_gpus:
        return [0]

    use_all = os.environ.get("REWRITE_USE_ALL_VISIBLE_GPUS", "1").strip().lower() in ("1", "true", "yes")
    if use_all:
        print(f"[Rewrite] 使用全部可见逻辑 GPU: {free_gpus}", flush=True)
        return free_gpus

    prefer_generator = os.environ.get("REWRITE_PREFER_GENERATOR_DEVICE", "0").strip().lower() in ("1", "true", "yes")
    preferred = parse_cuda_index(generator_device)
    if prefer_generator and preferred is not None and preferred in free_gpus:
        chosen = [preferred]
        print(
            f"[Rewrite] 按 REWRITE_PREFER_GENERATOR_DEVICE=1 固定使用 generator_device={generator_device}（逻辑 GPU {chosen}）。",
            flush=True,
        )
        return chosen

    chosen = _rewrite_gpu_candidates(free_gpus, generator_device)
    rows = query_visible_gpu_memory()
    mem_map = {idx: (free_b, total_b) for idx, free_b, total_b in rows}
    idx = chosen[0]
    free_b, total_b = mem_map.get(idx, (0, 1))
    print(
        f"[Rewrite] 自动选择 GPU={idx}（free={free_b / (1024**3):.2f}GB/"
        f"{total_b / (1024**3):.2f}GB，generator_device={generator_device}）",
        flush=True,
    )
    return chosen


def prepare_dpo_trainer_args(args, llm_device: str) -> None:
    """
    在构造 DPOTrainer **之前**调用。

    全局 DPOConfig 会在首次访问 ``args.device`` 时把 ``_setup_devices`` 缓存在
    ``cuda:0``；后续 epoch 若 7B 改到 ``cuda:1``，会出现 batch 在 0、权重在 1 的
    device mismatch。此处强制刷新缓存并对齐到 llm_device。
    """
    idx = parse_cuda_index(llm_device)
    dev = torch.device(llm_device) if idx is not None else torch.device("cpu")
    args._n_gpu = 1
    if idx is not None and torch.cuda.is_available():
        torch.cuda.set_device(idx)
    # TrainingArguments._setup_devices 是 cached_property，写入 __dict__ 可跳过重算。
    args.__dict__["_setup_devices"] = dev


def disable_trainer_data_parallel(trainer, llm_device: str) -> None:
    """
    禁止 HuggingFace Trainer 因可见多卡而启用 nn.DataParallel。

    注意：这不影响双卡分卡（检测器/RoBERTa 在 other_device，7B 在 generator_device）。
    DataParallel 会把同一份模型复制到所有可见 GPU 上做 batch 切分，与分卡设计无关，
    且会在他人占满某张卡时导致 OOM。DPO 7B 应只在 llm_device 单卡上训练。
    """
    prepare_dpo_trainer_args(trainer.args, llm_device)
    print(
        f"[GPU] DPO Trainer 禁用 DataParallel，7B 固定在 {llm_device}（"
        f"Trainer.device={trainer.args.device}，"
        f"可见逻辑 GPU 数={torch.cuda.device_count()}，分卡逻辑不变）",
        flush=True,
    )


def release_parent_cuda(reason: str) -> None:
    """
    卸掉主进程里 DPO/Trainer 留住的 7B。

    accelerate 把 Accelerator 放在进程级单例里，只 del Trainer 不会释放权重。
    子进程再往同一张卡加载第二份 Llama 时就会 OOM。
    """
    try:
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state(reset_partial_state=True)
    except Exception as exc:
        print(f"[GPU] 重置 Accelerator 状态失败（{reason}）: {exc}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    print(f"[GPU] 已释放主进程 LLM 显存（{reason}）| {_format_gpu_snapshot(query_visible_gpu_memory())}", flush=True)


def retain_gpus_for_7b(gpu_ids: List[int], min_free_gib: float = 16.0) -> List[int]:
    """只保留还能再装下一份 7B 的卡。装不下的卡留给主进程已有占用，避免子进程叠上去。"""
    rows = query_visible_gpu_memory()
    free_map = {idx: free_b for idx, free_b, _ in rows}
    need = _gib_to_bytes(min_free_gib)
    kept = [idx for idx in gpu_ids if free_map.get(idx, 0) >= need]
    dropped = [idx for idx in gpu_ids if idx not in kept]
    if dropped:
        print(
            f"[GPU] 这些卡空闲不足 {min_free_gib:.0f}GiB，不在上面加载 7B: {dropped} | "
            f"{_format_gpu_snapshot(rows)}",
            flush=True,
        )
    if not kept:
        raise RuntimeError(
            f"没有 GPU 空闲达到 {min_free_gib:.0f}GiB，拒绝再加载 7B。快照: {_format_gpu_snapshot(rows)}"
        )
    return kept


def pick_freest_visible_cuda_index() -> Optional[int]:
    rows = query_visible_gpu_memory()
    if not rows:
        return None
    print(f"[train] 符号化前可见 GPU 显存快照: {_format_gpu_snapshot(rows)}", flush=True)
    return max(rows, key=lambda x: x[1])[0]


def run_symbolic_stage_subprocess(comm: int, epoch: int, max_samples: int) -> None:
    cmd = [
        sys.executable,
        "-m",
        "utils.symbolic_finetune",
        "--comm",
        str(comm),
        "--epoch",
        str(epoch),
        "--max-samples",
        str(max_samples),
    ]
    env = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prev_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_root if not prev_path else repo_root + os.pathsep + prev_path
    chosen = pick_freest_visible_cuda_index()
    if chosen is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(chosen)
        print(
            f"[train] 符号化阶段独立子进程绑定 CUDA_VISIBLE_DEVICES={chosen}（子进程逻辑卡 cuda:0）",
            flush=True,
        )
    else:
        print("[train] 符号化阶段未检测到可见 CUDA，子进程将按 CPU/默认设备运行。", flush=True)
    subprocess.run(cmd, env=env, check=True)
