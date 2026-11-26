"""
DPO 构造阶段：符号化辅助（与 DPO 后二阶段 symbolic_finetune 分离）。

职责：
1) 产出 structured 字段供「检测器主 + λ·符号分」的辅票加权与落盘；优化主体仍是 DPO/检测器序，符号化不可喧宾夺主；
2) 提供 symbolic_rewrite_text 供风格检测；候选池内与原文并列，由 final_score 小权重参与排序。
"""

from __future__ import annotations

import difflib
from typing import Any, Dict, Optional

from .salf_symbolic import run_symbolic_optimization


def _score_from_parse_and_edit(
    original: str, optimized: str, parse_failed: bool, suggestion: str
) -> float:
    """0~1：parse 失败为 0；否则综合「与原文差异度」与 suggestion 长度。"""
    if parse_failed or not (optimized or "").strip():
        return 0.0
    o0, o1 = (original or "").strip(), (optimized or "").strip()
    if not o0:
        return 0.5 if o1 else 0.0
    ratio = difflib.SequenceMatcher(None, o0, o1).ratio()
    # 有改动时 ratio<1，仍给基础分；完全相同时倾向低分（未提供有效改写）
    base = 0.35 + 0.55 * ratio
    bonus = min(0.1, len((suggestion or "").strip()) / 2000.0)
    return float(max(0.0, min(1.0, base + bonus)))


def _normalize_debate_record(debate_record: Any) -> Dict[str, Any]:
    if debate_record is None:
        return {}
    if isinstance(debate_record, dict):
        return debate_record
    return {}


def run_symbolic_for_dpo_candidate(
    news: str,
    sym_cfg: Dict[str, Any],
    *,
    current_prompt: str = "DPO preference context: optimize this bot tweet simulation for human-likeness.",
    debate_record: Any = None,
    global_stats: Optional[str] = None,
    sample_weight_context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    对单条候选文本调用既有 run_symbolic_optimization，返回统一结构。
    - debate_record：人门/SALF 辩论 JSON，供 _build_symbolic_instruction_text 中 [DEBATE_HUMAN_VS_BOT] 使用。
    - global_stats / sample_weight_context：与 symbolic_finetune 一致，注入符号化侧全局与单条「权重/检测器」参考。
    parse_failed 时：symbolic_score=0，symbolic_rewrite_text=原文，并打非静默说明（由调用方再次 print）。
    """
    news = (news or "").strip()
    if not news:
        return {
            "symbolic_score": 0.0,
            "symbolic_rewrite_text": "",
            "symbolic_rationale": "",
            "parse_failed": True,
            "source": "empty_input",
            "_log": {},
        }

    sc = dict(sym_cfg or {})
    mode = str(sc.get("mode", "api")).strip().lower()
    llm_model = sc.get("llm_model", "deepseek-chat")
    gen_model = sc.get("generator_model", llm_model)
    strict_symbolic = bool(sc.get("strict_symbolic", True))
    dr = _normalize_debate_record(debate_record)
    gs = (global_stats or "").strip() or None
    sw_def = (
        "DPO 阶段：检测器/DPO 为主，符号化为辅；无单条摘要时请依据 [DPO_GLOBAL_STATS] 与 [DEBATE_HUMAN_VS_BOT]，"
        "勿以符号化为唯一优化目标。"
    )
    sw = (sample_weight_context or "").strip() or sw_def

    try:
        op, on, log = run_symbolic_optimization(
            news,
            current_prompt,
            dr,
            llm_model,
            gen_model,
            global_stats=gs,
            sample_weight_context=sw,
            mode=mode,
            remote_model=sc.get("remote_model"),
            local_model=sc.get("local_model"),
            fallback_to_local=bool(sc.get("fallback_to_local", False)),
            device=sc.get("symbolic_device") or sc.get("device"),
            api_base_url=sc.get("api_base_url"),
            api_model=sc.get("api_model"),
            api_key=sc.get("api_key"),
            api_key_env=str(sc.get("api_key_env", "DEEPSEEK_API_KEY")),
            api_timeout_sec=float(sc.get("api_timeout_sec", 180)),
            api_max_tokens=int(sc.get("api_max_tokens", 1024)),
            strict_symbolic=strict_symbolic,
        )
    except Exception as e:
        print(
            f"[symbolic_dpo_assist] 非静默失败，回退 parse_failed：{e}",
            flush=True,
        )
        return {
            "symbolic_score": 0.0,
            "symbolic_rewrite_text": news,
            "symbolic_rationale": f"exception: {e!r}",
            "parse_failed": True,
            "source": "exception",
            "_log": {"error": str(e)},
        }

    if not isinstance(log, dict):
        log = {}
    parse_failed = bool(log.get("parse_failed", False))
    suggestion = str(log.get("symbolic_suggestion", "") or "")
    log_rationale = str(log.get("symbolic_rationale", "") or "").strip()
    src = str(log.get("symbolic_source") or log.get("symbolic_meta", {}).get("source", "unknown"))
    if isinstance(log.get("symbolic_meta"), dict) and src == "unknown":
        src = str(log["symbolic_meta"].get("source", "unknown"))

    model_score: Optional[float] = None
    if "symbolic_score" in log:
        try:
            v = float(log["symbolic_score"])
            if 0.0 <= v <= 1.0:
                model_score = v
        except (TypeError, ValueError):
            pass

    if parse_failed:
        print(
            f"[symbolic_dpo_assist] parse_failed=True source={src}，symbolic_score=0，rewrite=原文",
            flush=True,
        )
        rw = news
        sr = 0.0
    else:
        rw = (on or news).strip()
        if not rw:
            rw = news
            parse_failed = True
            sr = 0.0
            print(
                f"[symbolic_dpo_assist] 空改写，回退原文并记 parse_failed source={src}",
                flush=True,
            )
        elif model_score is not None:
            sr = float(model_score)
        else:
            sr = _score_from_parse_and_edit(news, rw, False, suggestion)

    if log_rationale:
        rationale = log_rationale[:4000]
    else:
        rationale = suggestion[:4000] if suggestion else (
            f"optimized_prompt_head={op[:500]!r}" if op else ""
        )

    return {
        "symbolic_score": float(max(0.0, min(1.0, sr))),
        "symbolic_rewrite_text": rw,
        "symbolic_rationale": rationale,
        "parse_failed": bool(parse_failed),
        "source": src,
        "_log": log,
    }
