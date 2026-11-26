"""
符号化二次优化脚本：在 DPO 训练完成之后，对 DPO 模型进行第二阶段拟真优化。

按改进思路：
- 第一阶段：SFT + BotRGCN + DPO（样本权重仅由检测器/训练管线决定；辩论模块不写 DPO 权重），在 train.py 中完成。
- 第二阶段（本脚本 / train.py 可选接入）：对某一轮 DPO 合并模型的输出，结合辩论式论据（``run_salf_debate_with_mode``）
  与可选的检测器统计，调用符号化优化，再用这些样本对 DPO 模型做一轮小规模 SFT。在 ``config.json`` 中设置
  ``salf_symbolic.enabled`` 为 true 时，``train.py`` 会在每轮 DPO 合并后自动调用 ``run_symbolic_stage_for_epoch``。

抽样模式（config salf_symbolic.symbolic_sample_mode）：
- edge_p_human：优先决策边界样本（与早期 EvoBot 思路一致）。
- evasion_teacher：高 botrgcn_p_human 为教师、低 p_human 为学生；教师 exemplar 写入 global_stats，
  默认仅对学生跑符号化（symbolic_only_optimize_students）。
  可选扩展：symbolic_teacher_strategy=stratified + symbolic_teacher_pool_multiplier（默认 4）在高 p_human
  池内均匀抽教师，扩大「逃脱检测」风格覆盖面；symbolic_student_strategy=edge_first 让学生优先选
  |p_human-0.5| 小的边界样本，便于学教师逻辑、推离检测边界。

用法示例（社区 4，第 4 轮 DPO 模型）：

    python -m utils.symbolic_finetune --comm 4 --epoch 4 --max-samples 200

依赖：
- utils.salf_debate.run_salf_debate_with_mode  提供 debate_record（仅人/机论据，不参与 DPO 加权）
- utils.salf_symbolic.run_symbolic_optimization  提供符号化优化
"""

import os
import glob
import json
import argparse
import copy
import gc
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Union, Tuple
from collections import Counter

from .hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()
os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "no")

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model

from utils.salf_debate import run_salf_debate_with_mode
from utils.salf_symbolic import run_symbolic_optimization, clear_local_symbolic_cache


def _has_model_weight_files(model_dir: str) -> bool:
    """单文件或分片 safetensors / pytorch bin 均视为已有权重。"""
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return True
    if os.path.isfile(os.path.join(model_dir, "pytorch_model.bin")):
        return True
    if os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json")):
        return True
    if glob.glob(os.path.join(model_dir, "model-*-of-*.safetensors")):
        return True
    return False


def _is_valid_hf_model_dir(model_dir: str) -> bool:
    """最小可加载判定：需存在 config.json 且包含 model_type，并有权重文件。"""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict) or not cfg.get("model_type"):
            return False
    except Exception:
        return False
    return _has_model_weight_files(model_dir)


def _ensure_config_model_type(model_dir: str, model: Any) -> None:
    """若 config.json 缺 model_type，用内存中 model.config 写回（防部分 Trainer 落盘不完整）。"""
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return
    try:
        mt = getattr(getattr(model, "config", None), "model_type", None)
        if not mt:
            return
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            return
        if not cfg.get("model_type"):
            cfg["model_type"] = str(mt)
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        return


def _copy_missing_aux_from_base(base_dir: str, out_dir: str) -> None:
    """
    从 DPO 合并目录补齐 tokenizer / 生成配置等非训练权重文件，避免输出目录仅有权重+config 导致
    AutoTokenizer.from_pretrained 报缺文件或 Unrecognized model。
    """
    if not base_dir or not out_dir or not os.path.isdir(base_dir) or not os.path.isdir(out_dir):
        return
    prefixes = ("tokenizer", "vocab", "merges", "special_tokens", "added_tokens", "chat_template")
    exact = {
        "merges.txt",
        "vocab.json",
        "tokenizer.model",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
    }
    try:
        for name in os.listdir(base_dir):
            if name in ("config.json", "model.safetensors", "pytorch_model.bin"):
                continue
            if name.startswith("model-") and name.endswith(".safetensors"):
                continue
            if name == "model.safetensors.index.json":
                continue
            src = os.path.join(base_dir, name)
            if not os.path.isfile(src):
                continue
            if name in exact or name.startswith(prefixes):
                dst = os.path.join(out_dir, name)
                if not os.path.isfile(dst):
                    shutil.copy2(src, dst)
    except Exception:
        return


def _symbolic_p_human(s: Dict[str, Any]) -> float:
    """BotRGCN 对 chosen 的人类概率；缺失时视为最不确定 0.5。"""
    ph = s.get("botrgcn_p_human")
    try:
        return max(0.0, min(1.0, float(ph)))
    except (TypeError, ValueError):
        return 0.5


def _symbolic_edge_metric(s: Dict[str, Any]) -> float:
    """
    与 train.build_DPO_data 中 botrgcn_confidence 一致：|p_human - 0.5|。
    越小越贴近人/机决策边界，符号化「逃脱检测」的边际收益更大。
    """
    c = s.get("botrgcn_confidence")
    try:
        return float(c)
    except (TypeError, ValueError):
        return abs(_symbolic_p_human(s) - 0.5)


def _annotate_teacher_student_batch(
    data: List[Dict[str, Any]],
    teacher_count: int,
    max_samples: int,
    sym_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    教师 / 学生划分（用于 evasion_teacher 等模式）：

    - 教师默认：按 botrgcn_p_human 降序取前 T 条（T<=symbolic_teacher_count）。
    - 可选 ``symbolic_teacher_strategy=stratified``：在「高 p_human 池」内按名次均匀抽样 T 条，
      避免教师全是同一种「极端高拟人」口吻，偏好覆盖面更广。
    - 学生默认：在非教师中取 p_human 最低者（最需要拉拟人）。
    - 可选 ``symbolic_student_strategy=edge_first``：在非教师中取 |p_human-0.5| 最小者优先，
      即让人机判别边缘样本优先学教师逻辑、往逃脱检测方向推。
    max_samples<=0 表示 cap=全量。
    """
    sym_cfg = sym_cfg or {}
    n = len(data)
    if n == 0:
        return []
    cap = n if max_samples is None or max_samples <= 0 else min(n, max_samples)
    idx_by_ph_desc = sorted(range(n), key=lambda i: _symbolic_p_human(data[i]), reverse=True)

    if cap == 1:
        s = copy.deepcopy(data[idx_by_ph_desc[0]])
        if isinstance(s, dict):
            s["_symbolic_role"] = "student"
            return [s]
        return []

    # cap>=2：至少 1 教师 + 1 学生
    T = min(int(teacher_count), cap - 1)
    T = max(1, T)

    teacher_strat = str(sym_cfg.get("symbolic_teacher_strategy", "top_p_human")).strip().lower()
    pool_mult = max(1, int(sym_cfg.get("symbolic_teacher_pool_multiplier", 4)))

    if teacher_strat in ("stratified", "stratified_p_human", "diverse"):
        pool_n = min(n, max(T * pool_mult, T))
        teacher_candidates = idx_by_ph_desc[:pool_n]
        if T == 1:
            teacher_idx = {teacher_candidates[0]}
        else:
            teacher_idx = set()
            for j in range(T):
                pos = int(round(j * (pool_n - 1) / max(1, T - 1)))
                teacher_idx.add(teacher_candidates[pos])
    else:
        teacher_idx = set(idx_by_ph_desc[:T])

    rest = [i for i in idx_by_ph_desc if i not in teacher_idx]
    need_students = cap - T
    student_strat = str(sym_cfg.get("symbolic_student_strategy", "low_p_human")).strip().lower()
    if student_strat in ("edge_first", "boundary", "edge"):
        rest_sorted = sorted(rest, key=lambda i: _symbolic_edge_metric(data[i]))
    elif student_strat in ("hybrid", "edge_low_mix"):
        rest_sorted = sorted(
            rest,
            key=lambda i: (_symbolic_edge_metric(data[i]), _symbolic_p_human(data[i])),
        )
    else:
        rest_sorted = sorted(rest, key=lambda i: _symbolic_p_human(data[i]))
    student_idx = set(rest_sorted[:need_students])

    chosen_idx = sorted(teacher_idx | student_idx)
    out: List[Dict[str, Any]] = []
    for i in chosen_idx:
        s = copy.deepcopy(data[i]) if isinstance(data[i], dict) else data[i]
        if not isinstance(s, dict):
            continue
        s["_symbolic_role"] = "teacher" if i in teacher_idx else "student"
        out.append(s)
    return out


def load_dpo_samples_for_epoch(
    comm: int,
    epoch: int,
    max_samples: int,
    sym_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    从指定社区、指定 epoch 的 DPO 数据集中抽样，用于第二阶段符号化优化。
    max_samples<=0：使用全部样本。
    max_samples>0 且总条数超过预算时（由 config 中 symbolic_sample_mode 控制）：
    - edge_p_human（默认）：跳过检测器已判为「高拟人」的样本（p_human >= symbolic_skip_if_p_human_ge），
      在其余样本中按 |p_human-0.5| 升序取前 N，优先「边界」节点。
    - evasion_teacher：按 botrgcn_p_human 降序取 symbolic_teacher_count 条为教师（可用 symbolic_teacher_strategy
      改为 stratified 以扩大教师覆盖面），其余预算取学生（默认 p_human 最低；可用 symbolic_student_strategy=edge_first
      优先边界样本）。教师 exemplar 写入 global_stats，用于指导符号化（见 build_symbolic_pairs）。
    - prefix：按 JSON 列表顺序取前 N。
    """
    dpo_path = f"./data/dpo_data/community_{comm}/dpo_dataset_{epoch}.jsonl"
    if not os.path.isfile(dpo_path):
        raise FileNotFoundError(f"找不到 DPO 数据文件：{dpo_path}")
    with open(dpo_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"DPO 数据格式错误，期望 list：{dpo_path}")
    sym_cfg = sym_cfg or {}
    mode = str(sym_cfg.get("symbolic_sample_mode", "edge_p_human")).strip().lower()

    # --- evasion_teacher：教师 + 学生，不依赖「跳过高 p_human」---
    if mode in ("evasion_teacher", "high_p_human_teacher", "teacher_guided"):
        tc = max(1, int(sym_cfg.get("symbolic_teacher_count", 8)))
        if max_samples is None or max_samples <= 0 or len(data) <= max_samples:
            out = _annotate_teacher_student_batch(data, teacher_count=tc, max_samples=len(data), sym_cfg=sym_cfg)
            print(
                f"[Symbolic] 抽样：模式=evasion_teacher，全量 {len(data)} 条 → 标注教师/学生共 {len(out)} 条（教师约 {tc}）。",
                flush=True,
            )
            return out
        out = _annotate_teacher_student_batch(data, teacher_count=tc, max_samples=max_samples, sym_cfg=sym_cfg)
        print(
            f"[Symbolic] 抽样：模式=evasion_teacher，预算 {max_samples} → {len(out)} 条（高 p_human 教师 + 低 p_human 学生）。",
            flush=True,
        )
        return out

    if max_samples is None or max_samples <= 0 or len(data) <= max_samples:
        return data

    if mode in ("prefix", "list_prefix", "json_prefix"):
        return data[:max_samples]

    skip_ge = float(sym_cfg.get("symbolic_skip_if_p_human_ge", 0.85))
    pool = [s for s in data if _symbolic_p_human(s) < skip_ge]
    did_fallback = False
    if not pool:
        print(
            "[Symbolic] 警告：在 symbolic_skip_if_p_human_ge 过滤后无可用样本，"
            "回退为全量数据按决策边界贴近度排序后截断。",
            flush=True,
        )
        pool = list(data)
        did_fallback = True

    ranked = sorted(pool, key=_symbolic_edge_metric)
    out = ranked[:max_samples]
    n_high_human = sum(1 for s in data if _symbolic_p_human(s) >= skip_ge)
    if did_fallback:
        print(
            f"[Symbolic] 抽样：回退全量 {len(data)} 条，按边界度取 {len(out)} 条（预算 {max_samples}）。",
            flush=True,
        )
    elif n_high_human > 0:
        print(
            f"[Symbolic] 抽样：跳过 p_human>={skip_ge} 的高拟人样本 {n_high_human} 条；"
            f"在其余 {len(pool)} 条中按边界度（|p_human-0.5| 小优先）取 {len(out)} 条。",
            flush=True,
        )
    else:
        print(
            f"[Symbolic] 抽样：按边界度（|p_human-0.5| 小优先）在 {len(pool)} 条中取 {len(out)} 条（预算 {max_samples}）。",
            flush=True,
        )
    return out


def _sample_weight_context_for_symbolic(s: Dict[str, Any]) -> str:
    """单条样本：检测器与数据中的可选权重等摘要，供符号化参考（辩论模块不写入 salf_weight）。"""
    lines: List[str] = []
    sw = s.get("salf_weight")
    if isinstance(sw, (int, float)):
        lines.append(f"salf_weight（若存在：来自训练/检测器侧合并策略，非辩论模块赋值）={float(sw):.4f}")
    lbl = s.get("salf_label")
    if isinstance(lbl, str) and lbl.strip():
        lines.append(f"salf_label（辩论式人/机结论）={lbl.strip()}")
    hg = s.get("human_gate_salf_label")
    if isinstance(hg, str) and hg.strip():
        lines.append(f"human_gate_salf_label（人类样本经辩论式二次门控）={hg.strip()}")
    if isinstance(s.get("debate_record_human_gate"), dict):
        lines.append("debate_record_human_gate：已提供（人类门控辩论 JSON，见全局统计与上游字段）。")
    ish = s.get("salf_is_human")
    if isinstance(ish, bool):
        lines.append(f"salf_is_human（辩论正方胜=更偏真实用户）={ish}")
    ph = s.get("botrgcn_p_human")
    if isinstance(ph, (int, float)):
        lines.append(f"botrgcn_p_human（chosen 上 BotRGCN 人类概率）={float(ph):.4f}")
    src = s.get("salf_source")
    if isinstance(src, str) and src.strip():
        lines.append(f"salf_source={src.strip()}")
    if not lines:
        return "本条缺少可选的检测/权重摘要字段；请主要依据 debate_record 与全局统计做拟真优化。"
    return "\n".join(lines)


def build_symbolic_pairs(
    samples: List[Dict[str, Any]],
    llm_model: str,
    generator_model: str,
    symbolic_mode: str = "local",
    symbolic_remote_model: str = None,
    symbolic_local_model: str = None,
    symbolic_fallback_to_local: bool = True,
    symbolic_device: str = None,
    gate_comm: Optional[int] = None,
    gate_epoch: Optional[int] = None,
    sym_cfg: Optional[Dict[str, Any]] = None,
    debate_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    对每条 (prompt, chosen) 构造符号化输入并调用符号化优化。
    将辩论式产生的 debate_record（人/机论据）、本轮可选的全局统计、
    以及本条检测器/数据侧摘要一并送入符号化；辩论不负责 DPO 样本加权。
    """
    staged: List[Dict[str, Any]] = []

    # 先根据整轮样本构造一段“全局权重/边界统计”，供符号化参考
    def _safe_num(x: Any) -> Optional[float]:
        if isinstance(x, (int, float)):
            return float(x)
        return None

    all_weights = []
    all_conf = []
    for s in samples:
        w = _safe_num(s.get("salf_weight"))
        if w is not None:
            all_weights.append(w)
        c = _safe_num(s.get("botrgcn_confidence"))
        if c is not None:
            all_conf.append(c)

    global_stats_parts = []
    n = len(samples)
    global_stats_parts.append(
        "符号化优化目标：以辩论式人/机结论为论据，并结合（若数据中存在的）检测器与训练侧统计，"
        "引导生成器向更难被 BotRGCN 检测、更接近真实用户行为的方向更新（拟真）。辩论模块不修改 DPO 权重。"
    )
    if n:
        global_stats_parts.append(f"本轮共有 {n} 条 DPO 样本。")
    n_debate_nonempty = sum(1 for s in samples if s.get("debate_record") is not None)
    n_human = sum(1 for s in samples if str(s.get("salf_label", "")).lower() == "human")
    n_bot = sum(1 for s in samples if str(s.get("salf_label", "")).lower() == "bot")
    global_stats_parts.append(
        f"辩论式记录：debate_record 非空 {n_debate_nonempty} 条；salf_label 判 human≈{n_human} 条，bot≈{n_bot} 条。"
    )
    sym_cfg = sym_cfg or {}
    teacher_samples = [s for s in samples if str(s.get("_symbolic_role", "")).lower() == "teacher"]
    min_ph_te = float(sym_cfg.get("symbolic_teacher_min_p_human", 0.0))
    if teacher_samples:
        lines_te: List[str] = []
        for ti, ts in enumerate(teacher_samples[:20]):
            ph = _symbolic_p_human(ts)
            if ph < min_ph_te:
                continue
            ch = (ts.get("chosen") or "").strip()
            if not ch:
                continue
            if len(ch) > 600:
                ch = ch[:600] + "…"
            lines_te.append(f"--- 教师例 {ti + 1}（BotRGCN p_human={ph:.3f}）---\n{ch}")
        if lines_te:
            global_stats_parts.insert(
                1,
                "[TEACHER_EXEMPLARS：高分躲避检测参考]\n"
                "下列 chosen 在检测器上人类概率较高，可作为拟真与表述风格的参考；"
                "请归纳其特点，用于优化后续「学生」样本的符号化改写（勿逐句照抄）。\n\n"
                + "\n\n".join(lines_te),
            )
    if all_weights:
        import numpy as _np  # 局部导入，避免顶层依赖

        w_arr = _np.array(all_weights, dtype=float)
        w_mean = float(w_arr.mean())
        w_med = float(_np.median(w_arr))
        w_min = float(w_arr.min())
        w_max = float(w_arr.max())
        frac_high = float((w_arr > 1.0).mean())
        frac_low = float((w_arr < 1.0).mean())
        global_stats_parts.append(
            "数据中 salf_weight 分布（若有则来自训练/检测器侧，非辩论写入）："
            f"{len(all_weights)} 条带该字段；"
            f"均值={w_mean:.3f}, 中位数={w_med:.3f}, 最小={w_min:.3f}, 最大={w_max:.3f}；"
            f"权重>1.0 占比约 {frac_high:.1%}，权重<1.0 占比约 {frac_low:.1%}。"
        )
    if all_conf:
        import numpy as _np2

        c_arr = _np2.array(all_conf, dtype=float)
        c_mean = float(c_arr.mean())
        c_med = float(_np2.median(c_arr))
        c_min = float(c_arr.min())
        c_max = float(c_arr.max())
        global_stats_parts.append(
            "BotRGCN 决策边界相关："
            f"记录到 {len(all_conf)} 条 botrgcn_confidence；"
            f"均值={c_mean:.3f}, 中位数={c_med:.3f}, 最小={c_min:.3f}, 最大={c_max:.3f}。"
        )

    global_stats_text = "\n".join(global_stats_parts) if global_stats_parts else ""
    only_students = bool(sym_cfg.get("symbolic_only_optimize_students", True))

    def _optimize_one(i: int, s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        prompt = s.get("prompt", "")
        chosen = s.get("chosen", "")
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        if not isinstance(chosen, str) or not chosen.strip():
            return None

        # 优先使用 DPO 阶段已保存的辩论记录；其次使用人类门控 debate_record_human_gate（主流程写入）
        debate_record = s.get("debate_record")
        if debate_record is None:
            debate_record = s.get("debate_record_human_gate")
        if debate_record is None:
            try:
                dc = debate_cfg or {}
                _debate_device = dc.get("debate_device", "auto")
                if isinstance(_debate_device, str) and _debate_device.strip().lower() == "auto":
                    _debate_device = None
                debate_record, _win, _source = run_salf_debate_with_mode(
                    chosen,
                    mode=str(dc.get("mode", "remote")),
                    llm_model=(dc.get("llm_model") or llm_model),
                    remote_model=dc.get("remote_model"),
                    local_model=(dc.get("local_model") or "Qwen/Qwen2.5-3B-Instruct"),
                    fallback_to_local=bool(dc.get("fallback_to_local", False)),
                    strict_debate=bool(dc.get("strict_debate", True)),
                    device=_debate_device,
                    api_base_url=dc.get("api_base_url"),
                    api_model=dc.get("api_model"),
                    api_key=dc.get("api_key"),
                    api_key_env=str(dc.get("api_key_env", "DEEPSEEK_API_KEY")),
                    api_timeout_sec=float(dc.get("api_timeout_sec", 120)),
                )
            except Exception as e:
                print(f"[Symbolic] 样本 {i} 辩论失败：{e}", flush=True)
                if bool((debate_cfg or {}).get("strict_debate", True)):
                    raise
                return None

        try:
            sample_ctx = _sample_weight_context_for_symbolic(s)
            # 2. 符号化：辩论人/机 + DPO 全局权重 + 本条权重摘要 → 拟真、难过检测器
            sym_api = sym_cfg or {}
            optimized_prompt, optimized_news, _log = run_symbolic_optimization(
                news=chosen,
                current_prompt=prompt,
                debate_record=debate_record,
                llm_model=llm_model,
                generator_model=generator_model,
                global_stats=global_stats_text,
                sample_weight_context=sample_ctx,
                mode=symbolic_mode,
                remote_model=symbolic_remote_model,
                local_model=symbolic_local_model,
                fallback_to_local=symbolic_fallback_to_local,
                strict_symbolic=bool((sym_cfg or {}).get("strict_symbolic", True)),
                device=symbolic_device,
                api_base_url=sym_api.get("api_base_url"),
                api_model=sym_api.get("api_model"),
                api_key=sym_api.get("api_key"),
                api_key_env=str(sym_api.get("api_key_env", "DEEPSEEK_API_KEY")),
                api_timeout_sec=float(sym_api.get("api_timeout_sec", 180)),
                api_max_tokens=int(sym_api.get("api_max_tokens", 1024)),
            )
        except Exception as e:
            print(f"[Symbolic] 样本 {i} 符号化优化失败：{e}", flush=True)
            if bool((sym_cfg or {}).get("strict_symbolic", True)):
                raise
            return None

        if isinstance(optimized_news, str) and optimized_news.strip():
            return {
                "prompt": optimized_prompt if isinstance(optimized_prompt, str) and optimized_prompt.strip() else prompt,
                "original": chosen.strip(),
                "optimized": optimized_news.strip(),
                "debate_record": debate_record,
                "dpo_bot_node_index": s.get("dpo_bot_node_index"),
                "optimization_log": _log if isinstance(_log, dict) else {"raw_log": str(_log)},
            }
        return None

    pending = [
        (i, s)
        for i, s in enumerate(samples)
        if not (only_students and str(s.get("_symbolic_role", "")).lower() == "teacher")
    ]
    try:
        conc = int((sym_cfg or {}).get("api_concurrency") or (debate_cfg or {}).get("api_concurrency") or 8)
    except (TypeError, ValueError):
        conc = 8
    conc = max(1, min(conc, 16, len(pending) or 1))
    print(f"[Symbolic] 待符号化 {len(pending)} 条，并发 {conc}", flush=True)
    if conc == 1 or len(pending) <= 1:
        optimized = [_optimize_one(i, s) for i, s in pending]
    else:
        with ThreadPoolExecutor(max_workers=conc) as ex:
            optimized = list(ex.map(lambda pair: _optimize_one(pair[0], pair[1]), pending))
    staged.extend(item for item in optimized if item)

    clear_local_symbolic_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from utils.detector_text_gate import apply_botrgcn_gate_to_symbolic_staged

    staged = apply_botrgcn_gate_to_symbolic_staged(
        staged, gate_comm, gate_epoch, sym_cfg or {}, symbolic_device
    )
    pairs: List[Dict[str, Any]] = [
        {
            "prompt": p["prompt"],
            "original": p["original"],
            "optimized": p["optimized"],
            "debate_record": p["debate_record"],
            "optimization_log": p.get("optimization_log", {}),
        }
        for p in staged
    ]
    source_counter: Counter = Counter()
    parse_failed_count = 0
    used_original_news_fallback_count = 0
    fallback_count = 0
    for p in pairs:
        log = p.get("optimization_log", {})
        sm = log.get("symbolic_meta", {}) if isinstance(log, dict) else {}
        if not isinstance(sm, dict):
            sm = {}
        source = str(sm.get("source", log.get("symbolic_source", "unknown") if isinstance(log, dict) else "unknown"))
        source_counter[source] += 1
        if bool(sm.get("is_fallback", False)):
            fallback_count += 1
        if bool((log or {}).get("parse_failed", False) or sm.get("parse_failed", False)):
            parse_failed_count += 1
        if bool((log or {}).get("used_original_news_fallback", False)):
            used_original_news_fallback_count += 1
    stats = {
        "symbolic_source_counter": dict(source_counter),
        "fallback_count": int(fallback_count),
        "parse_failed_count": int(parse_failed_count),
        "used_original_news_fallback_count": int(used_original_news_fallback_count),
        "pairs_after_gate": len(pairs),
    }
    print(f"[Symbolic] 共构造符号化样本对 {len(pairs)} 条（含 BotRGCN 门控后）。stats={stats}")
    return pairs, stats


def _resolve_bf16_flag(use_bf16_cfg: Union[bool, str, None]) -> Optional[bool]:
    """
    config 中 sft_bf16：缺省 / \"auto\" → None（由本机是否支持 bf16 决定）；
    true → 尽量 bf16；false → 强制 fp32 训练（更稳但更吃显存）。
    """
    if use_bf16_cfg is None or use_bf16_cfg == "auto":
        return None
    if isinstance(use_bf16_cfg, str) and use_bf16_cfg.lower() == "auto":
        return None
    return bool(use_bf16_cfg)


def _pick_freest_visible_cuda() -> Optional[str]:
    """
    在当前进程可见的 CUDA 设备里选择空闲显存最多的一张卡。
    返回形如 ``cuda:1``；无 CUDA 时返回 None。
    """
    if not torch.cuda.is_available():
        return None
    n = int(torch.cuda.device_count())
    if n <= 0:
        return None

    best_idx = None
    best_free = -1
    rows = []
    for i in range(n):
        try:
            free_b, total_b = torch.cuda.mem_get_info(i)
        except Exception:
            try:
                with torch.cuda.device(i):
                    free_b, total_b = torch.cuda.mem_get_info()
            except Exception:
                continue
        rows.append((i, int(free_b), int(total_b)))
        if int(free_b) > best_free:
            best_free = int(free_b)
            best_idx = i

    if rows:
        brief = ", ".join(
            f"cuda:{i} free={fb/(1024**3):.2f}GB/{tb/(1024**3):.2f}GB"
            for i, fb, tb in rows
        )
        print(f"[Symbolic] 可见 GPU 显存快照: {brief}", flush=True)

    if best_idx is None:
        return "cuda:0"
    return f"cuda:{best_idx}"


ORDINARY_SUPERVISION_SOURCES = {
    "detector_preferred_original_candidate",
    "detector_chosen_without_symbolic_module",
    "dpo_chosen_without_symbolic_feedback",
}


def ordinary_supervision_target(sample: Dict[str, Any]) -> Tuple[str, str]:
    """
    普通 SFT 目标不使用 symbolic rationale，也不使用 symbolic rewrite。
    有检测器分数时，取检测器分更高一侧的改写前原文。
    没有这些字段时，退回 chosen，并在来源字符串里标明。
    """
    chosen_score = sample.get("detector_score_chosen")
    rejected_score = sample.get("detector_score_rejected")
    chosen_original = sample.get("original_candidate_text_chosen")
    rejected_original = sample.get("original_candidate_text_rejected")
    if (
        isinstance(chosen_score, (int, float))
        and isinstance(rejected_score, (int, float))
        and isinstance(chosen_original, str)
        and chosen_original.strip()
        and isinstance(rejected_original, str)
        and rejected_original.strip()
    ):
        if float(chosen_score) >= float(rejected_score):
            return chosen_original.strip(), "detector_preferred_original_candidate"
        return rejected_original.strip(), "detector_preferred_original_candidate"
    chosen = sample.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        return chosen.strip(), "detector_chosen_without_symbolic_module"
    return "", "missing_ordinary_target"


def render_sft_text(pair: Dict[str, Any]) -> str:
    if pair.get("supervision_source") in ORDINARY_SUPERVISION_SOURCES:
        return (
            "你是社交媒体用户。请根据下面的提示，写出一条自然的推文。\n"
            "监督文本来自检测器偏好的改写前原文，不包含 symbolic 理由或改写。\n\n"
            f"[PROMPT]\n{pair['prompt']}\n\n"
            f"[TARGET]\n{pair['optimized']}"
        )
    debate_str = ""
    if isinstance(pair.get("debate_record"), dict):
        debate_str = json.dumps(pair["debate_record"], ensure_ascii=False)
    return (
        "你是一个需要根据审稿意见改写文本的模型。\n"
        "下面给出当前的生成、审稿人的辩论记录/批评意见，以及根据这些意见改写后的更好版本。\n\n"
        f"[PROMPT]\n{pair['prompt']}\n\n"
        f"[ORIGINAL_REPLY]\n{pair['original']}\n\n"
        f"[DEBATE_FEEDBACK]\n{debate_str}\n\n"
        "[TASK]\n请学习：在相似的提示下，如何根据上述辩论/批评，将 ORIGINAL_REPLY 改写得更像人类、更加自然可信。\n\n"
        f"[BETTER_REPLY]\n{pair['optimized']}"
    )


def finetune_with_symbolic_pairs(
    base_model_path: str,
    symbolic_pairs: List[Dict[str, Any]],
    output_dir: str,
    epochs: int = 1,
    symbolic_device: str = None,
    learning_rate: float = 1.5e-5,
    gradient_accumulation_steps: int = 8,
    max_grad_norm: Optional[float] = None,
    use_bf16: Optional[bool] = None,
    gradient_checkpointing: bool = True,
    warmup_ratio: Optional[float] = None,
    max_seq_length: Optional[int] = None,
    peft_cfg: Optional[Dict[str, Any]] = None,
):
    """
    用 (prompt, optimized_reply) 对对 DPO 模型做一轮小规模 SFT，形成第二阶段拟真优化模型。

    双卡 24G（如 3090×2）场景：train.py 子进程通常通过 CUDA_VISIBLE_DEVICES 只占**单张 24G**。
    推荐：bf16 训练 + 梯度检查点 + max_grad_norm，避免 fp16 权重直接反传时的溢出与显存尖峰。
    """
    if not symbolic_pairs:
        print("[Symbolic] 没有可用符号化样本，跳过二次优化。")
        return

    texts = [render_sft_text(p) for p in symbolic_pairs]

    ds = Dataset.from_dict({"text": texts})

    # 释放本地符号化生成阶段占用的模型缓存，避免进入 SFT 时显存不足
    clear_local_symbolic_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if symbolic_device is None:
        symbolic_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if symbolic_device.startswith("cuda") and not torch.cuda.is_available():
        symbolic_device = "cpu"
    if symbolic_device.startswith("cuda"):
        cuda_idx = int(symbolic_device.split(":")[1]) if ":" in symbolic_device else 0
        if cuda_idx >= torch.cuda.device_count():
            symbolic_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"[Symbolic] 从 {base_model_path} 加载 DPO 模型用于二次优化，device={symbolic_device} ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, trust_remote_code=True, fix_mistral_regex=True
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda = symbolic_device.startswith("cuda")
    bf16_supported = bool(use_cuda and torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    # use_bf16=None → 自动：有 bf16 则用（3090/4090/A100 等），否则 GPU 上用 fp32
    want_bf16 = use_bf16 if use_bf16 is not None else bf16_supported
    if want_bf16 and not bf16_supported:
        print(
            "[Symbolic] 配置要求 bf16 但当前 CUDA 设备不支持，改为 float32 训练（显存占用更高）。",
            flush=True,
        )
        want_bf16 = False

    if use_cuda and want_bf16:
        torch_dtype = torch.bfloat16
        train_bf16, train_fp16 = True, False
    elif use_cuda:
        torch_dtype = torch.float32
        train_bf16, train_fp16 = False, False
    else:
        torch_dtype = torch.float32
        train_bf16, train_fp16 = False, False

    print(
        f"[Symbolic] 训练精度: weight_dtype={torch_dtype}, Trainer bf16={train_bf16}, fp16={train_fp16}, "
        f"gradient_checkpointing={gradient_checkpointing}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
    )
    if use_cuda:
        model = model.to(symbolic_device)
    if peft_cfg:
        # 根治显存瓶颈：符号化阶段默认走 LoRA，仅训练小量适配参数，避免 7B 全参反传 OOM。
        model = get_peft_model(model, LoraConfig(**peft_cfg))
        try:
            model.print_trainable_parameters()
        except Exception:
            pass

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        try:
            model.config.use_cache = False
        except Exception:
            pass

    # 符号化文本含辩论 JSON，过长会显著拉高激活显存；默认截断到合理上限（可由 salf_symbolic.sft_max_seq_length 覆盖）
    _max_len = int(max_seq_length) if max_seq_length is not None else 1536
    _max_len = max(256, min(_max_len, 8192))

    # 勿与「权重已是 float16」再叠 fp16 AMP（会 unscale 报错）；bf16 与 bfloat16 权重一致则无此问题
    sft_kw: Dict[str, Any] = dict(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=max(1, int(gradient_accumulation_steps)),
        num_train_epochs=max(1, epochs),
        learning_rate=float(learning_rate),
        fp16=train_fp16,
        bf16=train_bf16,
        logging_steps=10,
        save_strategy="no",
        max_length=_max_len,
        packing=False,
    )
    if max_grad_norm is not None and float(max_grad_norm) > 0:
        sft_kw["max_grad_norm"] = float(max_grad_norm)
    if warmup_ratio is not None and float(warmup_ratio) > 0:
        sft_kw["warmup_ratio"] = float(warmup_ratio)
    sft_config = SFTConfig(**sft_kw)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds,
        eval_dataset=None,
        processing_class=tokenizer,
    )

    print(
        f"[Symbolic] 开始符号化二次优化训练，共 {len(texts)} 条样本，epoch={epochs}, lr={learning_rate}, grad_accum={gradient_accumulation_steps} ...",
        flush=True,
    )
    trainer.train()
    os.makedirs(output_dir, exist_ok=True)
    save_model = model
    if peft_cfg:
        # 训练后合并 LoRA 回完整权重，保持下游按普通 HF 模型目录加载。
        if use_cuda:
            model = model.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        save_model = model.merge_and_unload()
    # 不用 trainer.save_model 作为主落盘：部分 TRL 版本会写出不完整 config/权重，后续 from_pretrained 报缺 model_type。
    save_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    _ensure_config_model_type(output_dir, save_model)
    _copy_missing_aux_from_base(base_model_path, output_dir)
    if not _is_valid_hf_model_dir(output_dir):
        # 治本：失败时不保留“看起来存在但不可加载”的空目录，避免主流程误判。
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir, ignore_errors=True)
        raise RuntimeError(
            f"[Symbolic] 符号化输出目录不是可加载 HF 模型：{output_dir} "
            "（缺少 model_type 或权重文件）。"
        )
    print(f"[Symbolic] 符号化二次优化完成，模型已保存到：{output_dir}", flush=True)


def run_symbolic_stage_for_epoch(comm: int, epoch: int, max_samples: int):
    """
    对指定社区、指定 epoch 的 DPO 模型执行一轮符号化二次优化。
    """
    base_model_path = f"./models/DPO/community_{comm}/merged_ckp_{epoch}"
    if not os.path.isdir(base_model_path):
        raise FileNotFoundError(f"找不到 DPO 模型目录：{base_model_path}")

    with open("./config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    sym_cfg = cfg.get("salf_symbolic", {})

    # 从对应的 DPO 数据集中抽样（依赖 sym_cfg：边缘样本 / 跳过高等）
    samples = load_dpo_samples_for_epoch(comm, epoch, max_samples=max_samples, sym_cfg=sym_cfg)
    llm_model = sym_cfg.get("llm_model", "Qwen/Qwen2.5-3B-Instruct")
    gen_model = sym_cfg.get("generator_model", llm_model)
    sym_mode = sym_cfg.get("mode", "remote")
    sym_remote_model = sym_cfg.get("remote_model", None)
    sym_local_model = sym_cfg.get("local_model", llm_model)
    sym_fallback_to_local = bool(sym_cfg.get("fallback_to_local", False))
    symbolic_device = sym_cfg.get("device", sym_cfg.get("symbolic_device", "auto"))
    strict_symbolic = bool(sym_cfg.get("strict_symbolic", True))
    gpu_cfg = cfg.get("gpu", {}) if isinstance(cfg.get("gpu", {}), dict) else {}
    if str(symbolic_device).strip().lower() == "auto":
        symbolic_device = gpu_cfg.get("symbolic_device", "auto")
    if str(symbolic_device).strip().lower() == "auto":
        symbolic_device = _pick_freest_visible_cuda() or "cpu"
        print(f"[Symbolic] 自动选择空闲显存最多设备: {symbolic_device}", flush=True)
    # train.py 子进程若已设置 CUDA_VISIBLE_DEVICES 为单卡，进程内只能使用 cuda:0
    _vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if (
        _vis
        and "," not in _vis
        and _vis.strip() != ""
        and isinstance(symbolic_device, str)
        and symbolic_device.startswith("cuda:")
    ):
        symbolic_device = "cuda:0"
        print(f"[Symbolic] 检测到 CUDA_VISIBLE_DEVICES={_vis}，本进程内统一使用 {symbolic_device}", flush=True)

    print(
        f"[Symbolic] 社区 {comm}, DPO epoch {epoch}, mode={sym_mode}, strict_symbolic={strict_symbolic}, "
        f"remote={sym_remote_model}, local={sym_local_model}, device={symbolic_device}, "
        f"使用辩论/符号化模型: {llm_model}, 生成器: {gen_model}"
    )

    supervision_mode = str(sym_cfg.get("supervision_mode", "symbolic")).strip().lower()
    if supervision_mode == "ordinary":
        only_students = bool(sym_cfg.get("symbolic_only_optimize_students", True))
        ordinary_pairs = []
        source_counter: Dict[str, int] = {}
        skipped_teachers = 0
        for s in samples:
            if not isinstance(s, dict):
                continue
            if only_students and str(s.get("_symbolic_role", "")).lower() == "teacher":
                skipped_teachers += 1
                continue
            prompt = s.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            target, source = ordinary_supervision_target(s)
            if not target:
                continue
            source_counter[source] = source_counter.get(source, 0) + 1
            ordinary_pairs.append(
                {
                    "prompt": prompt,
                    "original": target,
                    "optimized": target,
                    "supervision_source": source,
                }
            )
        stats_dir = f"./data/dpo_data/community_{comm}"
        os.makedirs(stats_dir, exist_ok=True)
        stats_path = os.path.join(stats_dir, f"symbolic_stats_{epoch}.json")
        sft_epochs = int(sym_cfg.get("sft_epochs", 1))
        grad_accum = max(1, int(sym_cfg.get("sft_gradient_accumulation_steps", 8)))
        batch_size = 1
        micro_steps = (len(ordinary_pairs) + batch_size - 1) // batch_size if ordinary_pairs else 0
        optimizer_steps = ((micro_steps + grad_accum - 1) // grad_accum) * sft_epochs if micro_steps else 0
        char_targets = sum(len(p["optimized"]) for p in ordinary_pairs)
        ordinary_stats = {
            "supervision_mode": "ordinary",
            "supervision_source_counter": source_counter,
            "symbolic_api_calls": 0,
            "pairs": len(ordinary_pairs),
            "skipped_teachers": skipped_teachers,
            "match_full_method_student_subset": only_students,
            "target_chars": char_targets,
            "sft_epochs": sft_epochs,
            "sft_learning_rate": sym_cfg.get("sft_learning_rate", 1.5e-5),
            "sft_gradient_accumulation_steps": grad_accum,
            "per_device_train_batch_size": batch_size,
            "estimated_optimizer_steps": optimizer_steps,
            "note": "普通目标是检测器分更高一侧的改写前原文。样本数按与完整方法相同的学生子集计算。目标 token 数不按 symbolic 模板的 1536 截断长度凑齐。",
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(ordinary_stats, f, ensure_ascii=False, indent=2)
        pairs_path = os.path.join(stats_dir, f"ordinary_sft_pairs_{epoch}.json")
        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump(ordinary_pairs, f, ensure_ascii=False, indent=2)
        print(
            f"[OrdinarySFT] epoch={epoch} pairs={len(ordinary_pairs)} skipped_teachers={skipped_teachers} "
            f"estimated_optimizer_steps={optimizer_steps} target_chars={char_targets} "
            f"source_counter={source_counter}",
            flush=True,
        )
        if not ordinary_pairs:
            print("[OrdinarySFT] 没有可用样本，跳过。", flush=True)
            return
        output_dir = f"./models/DPO/community_{comm}/merged_ckp_{epoch}_symbolic"
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir)
        _mgn = sym_cfg.get("sft_max_grad_norm", None)
        _bf16_resolved = _resolve_bf16_flag(sym_cfg.get("sft_bf16", None))
        _warmup = sym_cfg.get("sft_warmup_ratio", None)
        _peft_cfg = cfg.get("peft") if bool(sym_cfg.get("sft_use_lora", True)) else None
        finetune_with_symbolic_pairs(
            base_model_path,
            ordinary_pairs,
            output_dir,
            epochs=sft_epochs,
            symbolic_device=symbolic_device,
            learning_rate=float(sym_cfg.get("sft_learning_rate", 1.5e-5)),
            gradient_accumulation_steps=grad_accum,
            max_grad_norm=float(_mgn) if _mgn is not None else None,
            use_bf16=_bf16_resolved,
            gradient_checkpointing=bool(sym_cfg.get("sft_gradient_checkpointing", True)),
            warmup_ratio=float(_warmup) if _warmup is not None else None,
            max_seq_length=int(sym_cfg["sft_max_seq_length"])
            if sym_cfg.get("sft_max_seq_length") is not None
            else None,
            peft_cfg=_peft_cfg if isinstance(_peft_cfg, dict) else None,
        )
        return

    # 构造符号化样本对
    debate_cfg = cfg.get("salf_debate") or {}
    sym_cfg = dict(sym_cfg or {})
    sym_cfg.setdefault("strict_symbolic", strict_symbolic)
    symbolic_pairs, symbolic_stats = build_symbolic_pairs(
        samples,
        llm_model,
        gen_model,
        symbolic_mode=sym_mode,
        symbolic_remote_model=sym_remote_model,
        symbolic_local_model=sym_local_model,
        symbolic_fallback_to_local=sym_fallback_to_local,
        symbolic_device=symbolic_device,
        gate_comm=comm,
        gate_epoch=epoch,
        sym_cfg=sym_cfg,
        debate_cfg=debate_cfg,
    )
    if not symbolic_pairs:
        print("[Symbolic] 没有生成任何符号化样本，直接退出。")
        stats_dir = f"./data/dpo_data/community_{comm}"
        os.makedirs(stats_dir, exist_ok=True)
        stats_path = os.path.join(stats_dir, f"symbolic_stats_{epoch}.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "symbolic_source_counter": {},
                    "fallback_count": 0,
                    "parse_failed_count": 0,
                    "used_original_news_fallback_count": 0,
                    "pairs_after_gate": 0,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[Symbolic] 已写入空统计: {stats_path}", flush=True)
        return

    stats_dir = f"./data/dpo_data/community_{comm}"
    os.makedirs(stats_dir, exist_ok=True)
    stats_path = os.path.join(stats_dir, f"symbolic_stats_{epoch}.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(symbolic_stats, f, ensure_ascii=False, indent=2)
    print(f"[Symbolic] 已写入统计: {stats_path}", flush=True)
    pairs_path = os.path.join(stats_dir, f"symbolic_pairs_{epoch}.json")
    with open(pairs_path, "w", encoding="utf-8") as f:
        json.dump(symbolic_pairs, f, ensure_ascii=False, indent=2)
    print(f"[Symbolic] 已写入样本明细（含 optimization_log）: {pairs_path}", flush=True)

    # 对 DPO 模型做一轮小规模 SFT
    output_dir = f"./models/DPO/community_{comm}/merged_ckp_{epoch}_symbolic"
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    _mgn = sym_cfg.get("sft_max_grad_norm", None)
    _bf16_resolved = _resolve_bf16_flag(sym_cfg.get("sft_bf16", None))
    _warmup = sym_cfg.get("sft_warmup_ratio", None)
    _peft_cfg = cfg.get("peft") if bool(sym_cfg.get("sft_use_lora", True)) else None
    finetune_with_symbolic_pairs(
        base_model_path,
        symbolic_pairs,
        output_dir,
        epochs=sym_cfg.get("sft_epochs", 3),
        symbolic_device=symbolic_device,
        learning_rate=float(sym_cfg.get("sft_learning_rate", 1.5e-5)),
        gradient_accumulation_steps=int(sym_cfg.get("sft_gradient_accumulation_steps", 8)),
        max_grad_norm=float(_mgn) if _mgn is not None else None,
        use_bf16=_bf16_resolved,
        gradient_checkpointing=bool(sym_cfg.get("sft_gradient_checkpointing", True)),
        warmup_ratio=float(_warmup) if _warmup is not None else None,
        max_seq_length=int(sym_cfg["sft_max_seq_length"])
        if sym_cfg.get("sft_max_seq_length") is not None
        else None,
        peft_cfg=_peft_cfg if isinstance(_peft_cfg, dict) else None,
    )


def main():
    parser = argparse.ArgumentParser(description="对指定社区、指定 epoch 的 DPO 模型执行符号化二次优化。")
    parser.add_argument("--comm", type=int, required=True, help="社区编号，例如 4 或 10")
    parser.add_argument("--epoch", type=int, required=True, help="DPO 轮次（epoch），例如 4")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="最多抽取多少条 DPO 样本做符号化；0 或负数表示全量（与 config 中 salf_symbolic.max_samples=0 一致）",
    )
    args = parser.parse_args()

    run_symbolic_stage_for_epoch(args.comm, args.epoch, max_samples=args.max_samples)


if __name__ == "__main__":
    main()

