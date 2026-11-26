"""
训练断点续跑：根据磁盘产物推断已完成阶段，从失败点继续执行 train.py 全流程。

环境变量：
  TRAIN_AUTO_RESUME=1       启用自动续跑（默认跟随 config.pipeline.auto_resume）
  START_EPOCH=N             强制从 epoch N 开始（仍会跳过 N 内已完成子阶段）
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

STAGE_ORDER: Tuple[str, ...] = (
    "rewrite",
    "tweets_tensor",
    "detector",
    "debate",
    "dpo_data",
    "dpo_train",
    "symbolic",
)


def auto_resume_enabled(config: dict) -> bool:
    env = os.environ.get("TRAIN_AUTO_RESUME", "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    pipe = config.get("pipeline") or {}
    return bool(pipe.get("auto_resume", True))


def start_epoch_override(config: dict) -> Optional[int]:
    for key in ("START_EPOCH", "TRAIN_START_EPOCH"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit():
            return int(raw)
    pipe = config.get("pipeline") or {}
    val = pipe.get("resume_from_epoch")
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def is_valid_hf_model_dir(model_dir: str) -> bool:
    if not model_dir or not os.path.isdir(model_dir):
        return False
    cfg = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg):
        return False
    try:
        with open(cfg, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict) or not obj.get("model_type"):
            return False
    except Exception:
        return False
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return True
    if os.path.isfile(os.path.join(model_dir, "pytorch_model.bin")):
        return True
    if os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json")):
        return True
    if glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")):
        return True
    return False


def _mtime(path: str) -> float:
    if os.path.isfile(path):
        return os.path.getmtime(path)
    if os.path.isdir(path):
        cfg = os.path.join(path, "config.json")
        if os.path.isfile(cfg):
            return os.path.getmtime(cfg)
        return os.path.getmtime(path)
    return 0.0


def _newer_or_equal(path: str, ref: str, slack_sec: float = 2.0) -> bool:
    if not path or not (os.path.isfile(path) or os.path.isdir(path)):
        return False
    if not ref or not (os.path.isfile(ref) or os.path.isdir(ref)):
        return True
    return _mtime(path) + slack_sec >= _mtime(ref)


def paths_for_epoch(
    comm: int,
    epoch: int,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
) -> Dict[str, str]:
    return {
        "rewrite_json": os.path.join(processed_data_folder, f"id_tweet_dpo_{epoch}.json"),
        "tweets_tensor": os.path.join(processed_data_folder, f"tweets_tensor_dpo_{epoch}.pt"),
        "detector_ckpt": os.path.join(detector_folder, detector_ckpt_name_fn(comm, epoch, detector_type)),
        "human_gate": os.path.join(processed_data_folder, f"human_gate_{epoch}.json"),
        "dpo_dataset": os.path.join(dpo_dataset_path, f"community_{comm}", f"dpo_dataset_{epoch}.jsonl"),
        "merged_ckp": f"./models/DPO/community_{comm}/merged_ckp_{epoch}",
        "symbolic_ckp": f"./models/DPO/community_{comm}/merged_ckp_{epoch}_symbolic",
        "symbolic_stats": os.path.join(dpo_dataset_path, f"community_{comm}", f"symbolic_stats_{epoch}.json"),
    }


def vanilla_artifacts_complete(processed_data_folder: str) -> bool:
    jp = os.path.join(processed_data_folder, "id_tweet_vanilla.json")
    tp = os.path.join(processed_data_folder, "tweets_tensor_vanilla.pt")
    return os.path.isfile(jp) and os.path.getsize(jp) > 10 and os.path.isfile(tp)


def load_dpo_dataset_file(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return []


def load_human_gate_artifact(path: str) -> Tuple[List[Any], Dict[str, Any], Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    debate_robot_uids = payload.get("debate_robot_uids") or []
    debate_records = payload.get("debate_records_by_uid") or {}
    meta = payload.get("meta") or {}
    return list(debate_robot_uids), dict(debate_records), dict(meta)


def _epoch_chain_anchor_mtime(comm: int, epoch: int, config: dict, resolve_pretrained_dir_fn) -> float:
    """本 epoch 所依赖的上游 generator 产物时间戳；用于判断下游中间文件是否过期。"""
    if epoch <= 0:
        try:
            sft = resolve_sft_model_path(comm, resolve_pretrained_dir_fn)
        except FileNotFoundError:
            return 0.0
        return _mtime(sft)
    prev = epoch - 1
    sym_cfg = config.get("salf_symbolic") or {}
    sym_path = f"./models/DPO/community_{comm}/merged_ckp_{prev}_symbolic"
    dpo_path = f"./models/DPO/community_{comm}/merged_ckp_{prev}"
    sym_stats = f"./data/dpo_data/community_{comm}/symbolic_stats_{prev}.json"
    if (
        bool(sym_cfg.get("enabled", False))
        and is_valid_hf_model_dir(sym_path)
        and is_valid_hf_model_dir(dpo_path)
        and os.path.isfile(sym_stats)
        and _newer_or_equal(sym_path, dpo_path)
    ):
        return _mtime(sym_path)
    if is_valid_hf_model_dir(dpo_path):
        return _mtime(dpo_path)
    return 0.0


def _artifact_fresh_enough(path: str, anchor_mtime: float) -> bool:
    if not path:
        return False
    if not (os.path.isfile(path) or os.path.isdir(path)):
        return False
    if anchor_mtime <= 0:
        return True
    return _mtime(path) + 2.0 >= anchor_mtime


def is_stage_complete(
    comm: int,
    epoch: int,
    stage: str,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    resolve_pretrained_dir_fn=None,
) -> bool:
    pipe = config.get("pipeline") or {}
    sym_cfg = config.get("salf_symbolic") or {}
    pipeline_enabled = bool(pipe.get("enabled", True))
    symbolic_enabled = bool(sym_cfg.get("enabled", False))

    p = paths_for_epoch(
        comm,
        epoch,
        processed_data_folder=processed_data_folder,
        dpo_dataset_path=dpo_dataset_path,
        detector_folder=detector_folder,
        detector_ckpt_name_fn=detector_ckpt_name_fn,
        detector_type=detector_type,
    )
    anchor = 0.0
    if resolve_pretrained_dir_fn is not None:
        anchor = _epoch_chain_anchor_mtime(comm, epoch, config, resolve_pretrained_dir_fn)

    if stage == "rewrite":
        ok = os.path.isfile(p["rewrite_json"]) and os.path.getsize(p["rewrite_json"]) > 100
        return ok and _artifact_fresh_enough(p["rewrite_json"], anchor)
    if stage == "tweets_tensor":
        ok = os.path.isfile(p["tweets_tensor"])
        return ok and _artifact_fresh_enough(p["tweets_tensor"], anchor)
    if stage == "detector":
        ok = os.path.isfile(p["detector_ckpt"])
        return ok and _artifact_fresh_enough(p["detector_ckpt"], anchor)
    if stage == "debate":
        if not pipeline_enabled:
            return True
        ok = os.path.isfile(p["human_gate"]) and os.path.getsize(p["human_gate"]) > 10
        return ok and _artifact_fresh_enough(p["human_gate"], anchor)
    if stage == "dpo_data":
        rows = load_dpo_dataset_file(p["dpo_dataset"])
        ok = len(rows) > 0
        return ok and _artifact_fresh_enough(p["dpo_dataset"], anchor)
    if stage == "dpo_train":
        if not is_valid_hf_model_dir(p["merged_ckp"]):
            return False
        return _newer_or_equal(p["merged_ckp"], p["dpo_dataset"])
    if stage == "symbolic":
        if not symbolic_enabled:
            return True
        if not is_valid_hf_model_dir(p["merged_ckp"]):
            return False
        if not is_valid_hf_model_dir(p["symbolic_ckp"]):
            return False
        if not os.path.isfile(p["symbolic_stats"]):
            return False
        return _newer_or_equal(p["symbolic_ckp"], p["merged_ckp"])
    raise ValueError(f"unknown stage: {stage}")


def epoch_fully_complete(
    comm: int,
    epoch: int,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    resolve_pretrained_dir_fn=None,
) -> bool:
    sym_cfg = config.get("salf_symbolic") or {}
    final_stage = "symbolic" if bool(sym_cfg.get("enabled", False)) else "dpo_train"
    return is_stage_complete(
        comm,
        epoch,
        final_stage,
        config,
        processed_data_folder=processed_data_folder,
        dpo_dataset_path=dpo_dataset_path,
        detector_folder=detector_folder,
        detector_ckpt_name_fn=detector_ckpt_name_fn,
        detector_type=detector_type,
        resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
    )


def first_incomplete_stage(
    comm: int,
    epoch: int,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    resolve_pretrained_dir_fn=None,
) -> Optional[str]:
    for stage in STAGE_ORDER:
        if not is_stage_complete(
            comm,
            epoch,
            stage,
            config,
            processed_data_folder=processed_data_folder,
            dpo_dataset_path=dpo_dataset_path,
            detector_folder=detector_folder,
            detector_ckpt_name_fn=detector_ckpt_name_fn,
            detector_type=detector_type,
            resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
        ):
            return stage
    return None


def detect_start_epoch(
    comm: int,
    training_epoch: int,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    forced_start: Optional[int] = None,
    resolve_pretrained_dir_fn=None,
) -> int:
    for epoch in range(training_epoch):
        if not epoch_fully_complete(
            comm,
            epoch,
            config,
            processed_data_folder=processed_data_folder,
            dpo_dataset_path=dpo_dataset_path,
            detector_folder=detector_folder,
            detector_ckpt_name_fn=detector_ckpt_name_fn,
            detector_type=detector_type,
            resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
        ):
            start = epoch
            if forced_start is not None:
                start = max(start, forced_start)
            return start
    start = training_epoch
    if forced_start is not None:
        start = max(start, forced_start)
    return min(start, training_epoch)


def resolve_sft_model_path(comm: int, resolve_pretrained_dir_fn) -> str:
    path = resolve_pretrained_dir_fn(
        os.path.join("models", "SFT", f"sft_merged_ckp_{comm}"),
        os.path.join(f"comm_{comm}", "models", "SFT", f"sft_merged_ckp_{comm}"),
    )
    if path is None:
        raise FileNotFoundError(f"找不到社区 {comm} 的 SFT 合并模型")
    return path


def resolve_generator_path_for_epoch_start(comm: int, epoch: int, config: dict) -> str:
    if epoch <= 0:
        raise ValueError("resolve_generator_path_for_epoch_start 仅用于 epoch>=1")
    prev = epoch - 1
    sym_cfg = config.get("salf_symbolic") or {}
    sym_path = f"./models/DPO/community_{comm}/merged_ckp_{prev}_symbolic"
    dpo_path = f"./models/DPO/community_{comm}/merged_ckp_{prev}"
    sym_stats = f"./data/dpo_data/community_{comm}/symbolic_stats_{prev}.json"
    if (
        bool(sym_cfg.get("enabled", False))
        and is_valid_hf_model_dir(sym_path)
        and is_valid_hf_model_dir(dpo_path)
        and os.path.isfile(sym_stats)
        and _newer_or_equal(sym_path, dpo_path)
    ):
        return sym_path
    if is_valid_hf_model_dir(dpo_path):
        return dpo_path
    raise FileNotFoundError(
        f"续跑 epoch {epoch} 需要 merged_ckp_{prev} 或完整 merged_ckp_{prev}_symbolic，但未找到有效模型目录。"
    )


def resolve_generator_path_after_epoch(comm: int, epoch: int, config: dict) -> str:
    sym_cfg = config.get("salf_symbolic") or {}
    sym_path = f"./models/DPO/community_{comm}/merged_ckp_{epoch}_symbolic"
    dpo_path = f"./models/DPO/community_{comm}/merged_ckp_{epoch}"
    sym_stats = f"./data/dpo_data/community_{comm}/symbolic_stats_{epoch}.json"
    if (
        bool(sym_cfg.get("enabled", False))
        and is_valid_hf_model_dir(sym_path)
        and is_valid_hf_model_dir(dpo_path)
        and os.path.isfile(sym_stats)
        and _newer_or_equal(sym_path, dpo_path)
    ):
        return sym_path
    if is_valid_hf_model_dir(dpo_path):
        return dpo_path
    raise FileNotFoundError(f"epoch {epoch} 完成后找不到有效 generator 模型（DPO / symbolic）。")


def restore_all_inputs_for_epochs(
    all_inputs: dict,
    base_inputs: list,
    comm: int,
    through_epoch_inclusive: int,
    processed_data_folder: str,
    device: str,
) -> None:
    for epoch in range(0, through_epoch_inclusive + 1):
        pt_path = os.path.join(processed_data_folder, f"tweets_tensor_dpo_{epoch}.pt")
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(
                f"续跑需要 tweets_tensor_dpo_{epoch}.pt，但未找到: {pt_path}"
            )
        tw = torch.load(pt_path, map_location=device, weights_only=True)
        inp = base_inputs.copy()
        inp[1] = tw.to(device) if hasattr(tw, "to") else tw
        all_inputs[f"DPO{epoch} bot"] = inp


def load_detector_checkpoint(
    model,
    comm: int,
    epoch: int,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    device: str,
) -> str:
    ckpt = os.path.join(detector_folder, detector_ckpt_name_fn(comm, epoch, detector_type))
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"检测器 checkpoint 不存在: {ckpt}")
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return ckpt


@dataclass
class ResumeContext:
    enabled: bool
    start_epoch: int
    skip_vanilla: bool
    skip_detector_pretrain: bool
    detector_load_epoch: Optional[int]
    initial_model_path: str
    completed_stages: Dict[int, Set[str]] = field(default_factory=dict)

    def should_skip(self, epoch: int, stage: str) -> bool:
        if not self.enabled:
            return False
        if epoch < self.start_epoch:
            return True
        if epoch == self.start_epoch:
            return stage in self.completed_stages.get(epoch, set())
        return False


def build_resume_context(
    comm: int,
    training_epoch: int,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    resolve_pretrained_dir_fn,
    initial_sft_model_path: str,
) -> ResumeContext:
    forced = start_epoch_override(config)
    start_epoch = detect_start_epoch(
        comm,
        training_epoch,
        config,
        processed_data_folder=processed_data_folder,
        dpo_dataset_path=dpo_dataset_path,
        detector_folder=detector_folder,
        detector_ckpt_name_fn=detector_ckpt_name_fn,
        detector_type=detector_type,
        forced_start=forced,
        resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
    )

    skip_vanilla = vanilla_artifacts_complete(processed_data_folder)

    completed_stages: Dict[int, Set[str]] = {}
    incomplete = first_incomplete_stage(
        comm,
        start_epoch,
        config,
        processed_data_folder=processed_data_folder,
        dpo_dataset_path=dpo_dataset_path,
        detector_folder=detector_folder,
        detector_ckpt_name_fn=detector_ckpt_name_fn,
        detector_type=detector_type,
        resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
    )
    if incomplete is not None:
        idx = STAGE_ORDER.index(incomplete)
        completed_stages[start_epoch] = set(STAGE_ORDER[:idx])

    detector_load_epoch: Optional[int] = None
    skip_pretrain = False
    if start_epoch > 0:
        skip_pretrain = True
        detector_load_epoch = start_epoch - 1
    elif completed_stages.get(0) and "detector" in completed_stages[0]:
        skip_pretrain = True
        detector_load_epoch = 0

    if start_epoch == 0:
        initial_model_path = initial_sft_model_path
    else:
        initial_model_path = resolve_generator_path_for_epoch_start(comm, start_epoch, config)

    ctx = ResumeContext(
        enabled=True,
        start_epoch=start_epoch,
        skip_vanilla=skip_vanilla,
        skip_detector_pretrain=skip_pretrain,
        detector_load_epoch=detector_load_epoch,
        initial_model_path=initial_model_path,
        completed_stages=completed_stages,
    )
    _print_resume_plan(ctx, comm, training_epoch, incomplete)
    return ctx


def _print_resume_plan(
    ctx: ResumeContext,
    comm: int,
    training_epoch: int,
    first_incomplete: Optional[str],
) -> None:
    done_epochs = ctx.start_epoch
    print(
        f"\n[Resume] 社区 {comm} 自动续跑已启用：从 epoch {ctx.start_epoch} 继续 "
        f"(总 epoch={training_epoch})",
        flush=True,
    )
    if ctx.start_epoch >= training_epoch:
        print("[Resume] 所有 epoch 产物已完整，主循环将跳过。", flush=True)
        return
    if ctx.skip_vanilla:
        print("[Resume] 跳过 Vanilla 重写（产物已存在）", flush=True)
    if ctx.skip_detector_pretrain:
        print(
            f"[Resume] 跳过检测器 raw 预训练，将加载 comm_{comm}_ep{ctx.detector_load_epoch}_detector.pt",
            flush=True,
        )
    print(f"[Resume] 初始 generator model_path={ctx.initial_model_path}", flush=True)
    if first_incomplete:
        print(f"[Resume] epoch {ctx.start_epoch} 首个未完成子阶段: {first_incomplete}", flush=True)
    skipped = ctx.completed_stages.get(ctx.start_epoch) or set()
    if skipped:
        print(f"[Resume] epoch {ctx.start_epoch} 将跳过的子阶段: {sorted(skipped)}", flush=True)


def format_stage_status_table(
    comm: int,
    training_epoch: int,
    config: dict,
    *,
    processed_data_folder: str,
    dpo_dataset_path: str,
    detector_folder: str,
    detector_ckpt_name_fn,
    detector_type: str,
    resolve_pretrained_dir_fn=None,
) -> str:
    lines = ["[Resume] 各 epoch 阶段完成情况:"]
    for epoch in range(training_epoch):
        marks = []
        for stage in STAGE_ORDER:
            ok = is_stage_complete(
                comm,
                epoch,
                stage,
                config,
                processed_data_folder=processed_data_folder,
                dpo_dataset_path=dpo_dataset_path,
                detector_folder=detector_folder,
                detector_ckpt_name_fn=detector_ckpt_name_fn,
                detector_type=detector_type,
                resolve_pretrained_dir_fn=resolve_pretrained_dir_fn,
            )
            marks.append(f"{stage}:{'Y' if ok else 'N'}")
        lines.append(f"  epoch {epoch}: " + ", ".join(marks))
    return "\n".join(lines)
