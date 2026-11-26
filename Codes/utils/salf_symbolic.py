"""
基于 SALF 的符号化优化封装模块（供 SALF-EvoBot 使用）。

支持多种运行方式：
- remote: 调用 SALF-main 的 SymbolicOptimizer（依赖 SALF 与对应远程配置）
- local:  使用本地 Qwen 进行符号化改写（不依赖外部 LLM API）
- api:    OpenAI 兼容 Chat Completions（如 DeepSeek），密钥用环境变量

并支持 hybrid/auto：
- hybrid: 先 remote，失败自动回退 local
- auto:   如果 llm_model 看起来是远程模型名则优先 remote，否则走 local
"""

import os
import sys
import re
import json
import copy
from typing import Dict, Tuple, Optional, Any, List

from .hf_env import apply_hf_hub_endpoint, resolve_hf_hub_repo_id

apply_hf_hub_endpoint()


def _get_salf_root() -> str:
    """
    推断 SALF-main 目录的路径。

    本文件位于 ``<项目根>/utils/``。SALF 根目录取项目根的上一级 ``SALF-main``。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    parent_dir = os.path.dirname(project_root)
    salf_root = os.path.join(parent_dir, "SALF-main")
    return salf_root


def _run_symbolic_optimization_remote(
    news: str,
    current_prompt: str,
    debate_record: Dict,
    llm_model: str,
    generator_model: str,
    global_stats: Optional[str] = None,
    sample_weight_context: Optional[str] = None,
) -> Tuple[str, str, Dict]:
    """调用 SALF-main 的 SymbolicOptimizer（远程 API 路径）。"""
    salf_root = _get_salf_root()
    if not os.path.isdir(salf_root):
        raise ImportError(f"SALF-main 目录不存在，期望路径：{salf_root}")

    # 备份 sys.path 与可能冲突的模块
    original_sys_path = list(sys.path)
    sys.path.insert(0, salf_root)

    candidate_modules = [
        "agents",
        "prompts",
        "config",
        "utils",
        "optimization",
    ]
    backup_modules = {}

    try:
        import importlib

        # 备份已有模块，防止被 SALF 覆盖
        for name in candidate_modules:
            if name in sys.modules:
                backup_modules[name] = sys.modules.pop(name)

        # 动态导入 SALF 的 SymbolicOptimizer
        optimization_mod = importlib.import_module("optimization")
        SymbolicOptimizer = getattr(optimization_mod, "SymbolicOptimizer")

        optimizer = SymbolicOptimizer(
            llm_model_name=llm_model,
            generator_model_name=generator_model,
        )

        cp_in = _prepend_evobot_symbolic_context(current_prompt, global_stats, sample_weight_context)
        optimized_prompt, optimized_news, optimization_log = optimizer.optimize(
            news=news,
            current_prompt=cp_in,
            debate_record=debate_record,
        )
        return optimized_prompt, optimized_news, optimization_log

    finally:
        # 清理 SALF 导入的同名模块
        for name in candidate_modules:
            if name in sys.modules and name not in backup_modules:
                sys.modules.pop(name)

        # 恢复原有模块与 sys.path
        sys.modules.update(backup_modules)
        sys.path = original_sys_path


_REMOTE_MODEL_PREFIXES = ("gpt-", "o1", "o3", "deepseek")
_DEFAULT_LOCAL_QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# 与复现一致：不在本地符号化路径上降级到小模型；失败时由调用方处理或重试 Hub。
_LOCAL_FALLBACK_MODELS: List[str] = []
_LOCAL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def pick_best_cuda_device(min_free_gb: float = 8.0) -> str:
    """在多卡中选择空闲显存最多的 GPU；无可用 GPU 时返回 cpu。"""
    try:
        import torch
    except Exception:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    n = int(torch.cuda.device_count())
    if n <= 0:
        return "cpu"

    best_idx, best_free = -1, -1
    for i in range(n):
        try:
            with torch.cuda.device(i):
                free_b, _ = torch.cuda.mem_get_info()
            if free_b > best_free:
                best_idx, best_free = i, free_b
        except Exception:
            continue
    if best_idx < 0:
        return "cpu"
    if best_free < float(min_free_gb) * (1024**3):
        print(
            f"[SALF Symbolic] 警告：最佳 GPU{best_idx} 空闲显存 {best_free/(1024**3):.2f}GB (<{min_free_gb}GB)",
            flush=True,
        )
    return f"cuda:{best_idx}"


def _with_symbolic_meta(
    optimization_log: Any,
    *,
    source: str,
    mode: str,
    is_remote_salf: bool,
    is_fallback: bool,
    llm_model: Optional[str],
    local_model: Optional[str],
    parse_failed: bool,
) -> Dict[str, Any]:
    log = copy.deepcopy(optimization_log) if isinstance(optimization_log, dict) else {"raw_log": optimization_log}
    log["symbolic_meta"] = {
        "source": source,
        "mode": mode,
        "is_remote_salf": bool(is_remote_salf),
        "is_fallback": bool(is_fallback),
        "llm_model": llm_model,
        "local_model": local_model,
        "parse_failed": bool(parse_failed),
    }
    if isinstance(log.get("symbolic_style_export"), dict):
        log["symbolic_style_export"]["source"] = str(source)
    return log


def build_symbolic_style_export(
    *,
    original_text: str,
    symbolic_rewrite_text: str,
    symbolic_score: float,
    symbolic_rationale: str,
    parse_failed: bool,
    source: str,
) -> Dict[str, Any]:
    """
    供风格检测 / 下游落盘：统一导出结构（与 optimization_log 内 symbolic_style_export 一致）。
    """
    return {
        "original_text": (original_text or "").strip(),
        "symbolic_rewrite_text": (symbolic_rewrite_text or "").strip(),
        "symbolic_score": float(max(0.0, min(1.0, float(symbolic_score)))),
        "symbolic_rationale": (symbolic_rationale or "").strip(),
        "parse_failed": bool(parse_failed),
        "source": str(source),
    }


def _looks_like_remote_model(model_name: Optional[str]) -> bool:
    if not model_name or not isinstance(model_name, str):
        return False
    return model_name.lower().strip().startswith(_REMOTE_MODEL_PREFIXES)


def _resolve_local_model(local_model: Optional[str], llm_model: Optional[str], generator_model: Optional[str]) -> str:
    for candidate in (local_model, llm_model, generator_model):
        if isinstance(candidate, str) and candidate.strip() and not _looks_like_remote_model(candidate):
            s = candidate.strip()
            return resolve_hf_hub_repo_id(s) or s
    return _DEFAULT_LOCAL_QWEN_MODEL


def _load_local_qwen(model_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = resolve_hf_hub_repo_id(model_name) or model_name
    cache_key = (model_name, device)
    if cache_key in _LOCAL_CACHE:
        return _LOCAL_CACHE[cache_key], model_name

    tried = []
    last_err = None
    candidates = [model_name] + [m for m in _LOCAL_FALLBACK_MODELS if m != model_name]
    endpoint = os.environ.get("HF_ENDPOINT", "")
    for name in candidates:
        tried.append(name)
        try:
            model_kwargs = {
                "torch_dtype": torch.float16 if device != "cpu" else torch.float32,
            }
            if device != "cpu":
                model_kwargs["device_map"] = {"": device}
            model = AutoModelForCausalLM.from_pretrained(name, **model_kwargs)
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            _LOCAL_CACHE[(name, device)] = (model, tokenizer)
            _LOCAL_CACHE[(model_name, device)] = (model, tokenizer)
            print(f"[SALF Symbolic Local] 从 Hub 加载成功: {name}, endpoint={endpoint}", flush=True)
            return (model, tokenizer), name
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"本地符号化模型加载失败，尝试模型={tried}，最后错误：{last_err}")


def clear_local_symbolic_cache():
    """
    释放本地符号化模型缓存，避免后续训练阶段 OOM。
    """
    import gc
    import torch

    _LOCAL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_tag(content: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", content, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _parse_symbolic_score_0_1(text: str) -> Tuple[float, bool]:
    """从整段输出中解析 <symbolic_score>；合法 [0,1] 返回 (score, True)，否则 (0.0, False)。"""
    s = _parse_tag(text or "", "symbolic_score").strip()
    if not s:
        return 0.0, False
    try:
        v = float(s.replace(",", "."))
        if 0.0 <= v <= 1.0:
            return v, True
    except (TypeError, ValueError):
        pass
    return 0.0, False


def _prepend_evobot_symbolic_context(
    current_prompt: str,
    global_stats: Optional[str],
    sample_weight_context: Optional[str],
) -> str:
    """
    将「辩论式人/机结论 + 可选的全局/单条统计」注入 current_prompt，
    供远程 SymbolicOptimizer 与本地 Qwen 共用。全局与单条统计可含检测器或训练数据中的权重字段；
    辩论模块本身不写入 DPO 样本权重。
    """
    pieces = [
        "[Evobot 符号化任务说明]",
        "首要目标：提升真实社交媒体拟真（human-likeness），保持用户风格与语气一致。",
        "辅助目标：减少明显 AI-like / bot-like 模式；检测器分数仅作辅助信号，不能凌驾于拟真目标。",
        "硬约束：",
        "- Do NOT over-polish.",
        "- Do NOT make the text more formal unless the user's history is formal.",
        "- Preserve casual, incomplete, emotional, short, or noisy expressions when plausible.",
        "- Detector score is only an auxiliary signal, not the primary objective.",
        "- If debate criticism only says the text is not formal enough, do not fix it.",
        "- Prefer realistic imperfection over polished quality.",
        "",
    ]
    gs = (global_stats or "").strip()
    if gs:
        pieces.append(f"[DPO_GLOBAL_STATS]\n{gs[:1200]}\n")
    sw = (sample_weight_context or "").strip()
    if sw:
        pieces.append(f"[SAMPLE_DPO_WEIGHT]\n{sw[:800]}\n")
    pieces.append("[GENERATOR_PROMPT]")
    pieces.append(current_prompt)
    return "\n".join(pieces)


def _resolve_symbolic_api_key(api_key: Optional[str], api_key_env: str) -> str:
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    env = (api_key_env or "DEEPSEEK_API_KEY").strip() or "DEEPSEEK_API_KEY"
    v = os.environ.get(env, "")
    if not v:
        raise ValueError(
            f"符号化 API 需要密钥：请设置环境变量 {env}（勿将密钥写入 config.json 以免入库）。"
        )
    return v


def _openai_compatible_chat_completion(
    *,
    base_url: str,
    model: str,
    api_key: str,
    messages: List[Dict[str, str]],
    timeout_sec: float,
    max_tokens: int,
    temperature: float = 0.0,
) -> str:
    import json as _json
    import urllib.error
    import urllib.request

    root = (base_url or "").strip().rstrip("/")
    if not root:
        raise ValueError("api_base_url 为空")
    if root.endswith("/v1"):
        url = f"{root}/chat/completions"
    else:
        url = f"{root}/v1/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    data = _json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            payload = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"符号化 API HTTP {e.code}: {err_body[:1200]}") from e
    try:
        return str(payload["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"符号化 API 返回格式异常: {payload!r}") from e


def _build_symbolic_instruction_text(
    news: str,
    current_prompt: str,
    debate_record: Dict,
    global_stats: Optional[str],
    sample_weight_context: Optional[str],
) -> str:
    """与本地 Qwen 符号化共用同一套指令文本（再经 API 或本地 generate 执行）。"""
    debate_text = debate_record_summary_for_symbolic(debate_record, max_chars=4000)
    global_block = ""
    if isinstance(global_stats, str) and global_stats.strip():
        global_block = f"[DPO_GLOBAL_STATS]\n{global_stats.strip()[:1000]}\n\n"
    sample_block = ""
    if isinstance(sample_weight_context, str) and sample_weight_context.strip():
        sample_block = f"[SAMPLE_DPO_WEIGHT]\n{sample_weight_context.strip()[:800]}\n\n"
    return (
        "你是社交媒体拟真优化器。\n"
        "首要目标：提高真实社交媒体拟真，保持用户风格、语气、立场与自然波动。\n"
        "辅助目标：降低明显 AI-like / bot-like 痕迹；检测器分数仅作为辅助，不是主目标。\n"
        "禁止把文本改成新闻稿/客服声明/过度正式作文。\n"
        "硬约束：\n"
        "- Do NOT over-polish.\n"
        "- Do NOT make the text more formal unless the user's history is formal.\n"
        "- Preserve casual, incomplete, emotional, short, or noisy expressions when plausible.\n"
        "- Detector score is only an auxiliary signal, not the primary objective.\n"
        "- If debate criticism only says the text is not formal enough, do not fix it.\n"
        "- Prefer realistic imperfection over polished quality.\n"
        "你将同时看到：辩论论据（不只是结论）与可选检测器统计。\n"
        "请严格按标签输出（标签名必须小写；symbolic_score 为 0.0-1.0 的标量，表示符号化对「拟人/可发表」的置信度，与检测器分数无关）：\n"
        "<optimized_prompt>...</optimized_prompt>\n"
        "<symbolic_suggestion>...</symbolic_suggestion>\n"
        "<symbolic_score>0.0-1.0</symbolic_score>\n"
        "<symbolic_rationale>...</symbolic_rationale>\n"
        "<optimized_news>...</optimized_news>\n\n"
        f"{global_block}"
        f"{sample_block}"
        f"[CURRENT_PROMPT]\n{current_prompt}\n\n"
        f"[ORIGINAL_NEWS]\n{news}\n\n"
        f"[DEBATE_HUMAN_VS_BOT]\n{debate_text}\n"
    )


def debate_record_summary_for_symbolic(debate_record: Any, max_chars: int = 4000) -> str:
    """
    递归保留辩论论据关键字段，避免只剩 summary/decision 导致信息损失。
    """
    preferred_keys = {
        "judge",
        "rationale",
        "reason",
        "arguments",
        "positive",
        "negative",
        "opening",
        "rebuttal",
        "closing",
        "debate",
        "decision",
        "raw_reply",
        "signals",
        "debate_meta",
        "summary",
        "mode",
        "model_name",
    }

    lines: List[str] = []

    def _walk(obj: Any, prefix: str = ""):
        if len("\n".join(lines)) >= max_chars:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = str(k)
                p = f"{prefix}.{key}" if prefix else key
                if key in preferred_keys:
                    if isinstance(v, (dict, list)):
                        lines.append(f"{p}:")
                        _walk(v, p)
                    else:
                        lines.append(f"{p}: {str(v)[:600]}")
                else:
                    # 非关键字段也递归查找其内部关键字段
                    if isinstance(v, (dict, list)):
                        _walk(v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj[:20]):
                _walk(v, f"{prefix}[{i}]")
        else:
            if prefix:
                lines.append(f"{prefix}: {str(obj)[:600]}")

    _walk(debate_record)
    body = "\n".join(lines).strip()
    if not body:
        body = str(debate_record) if debate_record is not None else ""
    return body[:max_chars]


def _contains_explanatory_artifacts(text: str) -> bool:
    s = (text or "").strip().lower()
    bad_tokens = (
        "以下是",
        "优化后的",
        "建议",
        "```",
        "<optimized_prompt",
        "<symbolic_suggestion",
        "<symbolic_rationale",
        "<symbolic_score",
        "<optimized_news",
    )
    return any(tok in s for tok in bad_tokens)


def constrain_optimized_news(original_news: str, optimized_news: str) -> Tuple[str, bool]:
    """
    约束符号化正文，防止解释性污染与过度改写。
    返回：(final_news, used_original_fallback)
    """
    orig = (original_news or "").strip()
    out = (optimized_news or "").strip()
    out = re.sub(r"</?optimized_(?:prompt|news)>", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"</?symbolic_suggestion>", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"</?symbolic_rationale>", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"</?symbolic_score>", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"```.*?```", "", out, flags=re.DOTALL).strip()
    if (not out) or _contains_explanatory_artifacts(out):
        return orig, True
    # 简单语言桶约束：避免明显整段翻译
    orig_cjk = len(re.findall(r"[\u4e00-\u9fff]", orig))
    out_cjk = len(re.findall(r"[\u4e00-\u9fff]", out))
    orig_ascii = len(re.findall(r"[A-Za-z]", orig))
    out_ascii = len(re.findall(r"[A-Za-z]", out))
    if (orig_cjk > orig_ascii * 2 and out_ascii > out_cjk * 2) or (
        orig_ascii > orig_cjk * 2 and out_cjk > out_ascii * 2
    ):
        return orig, True
    max_len = max(280, 3 * max(len(orig), 1))
    if len(out) > max_len:
        return orig, True
    return out, False


def robust_validate_symbolic_output(
    *,
    original_news: str,
    current_prompt: str,
    raw_output: str,
) -> Tuple[str, str, str, float, str, Dict[str, Any]]:
    """
    严格解析 symbolic 双输出标签（含 symbolic_score 0~1、symbolic_rationale）。
    symbolic_score 缺失或非法时 symbolic_score=0.0 且计 parse_failed（见返回 info）。
    若最终 parse_failed：optimized_news=原文，symbolic_rationale='parse_failed'，symbolic_score=0.0
   （不覆盖检测器，仅作符号化侧分数）。
    """
    text = raw_output or ""
    optimized_prompt = _parse_tag(text, "optimized_prompt")
    symbolic_suggestion = _parse_tag(text, "symbolic_suggestion")
    optimized_news = _parse_tag(text, "optimized_news")
    symbolic_rationale_tag = _parse_tag(text, "symbolic_rationale")
    sym_score, score_ok = _parse_symbolic_score_0_1(text)

    parse_failed = False
    if not optimized_prompt:
        parse_failed = True
        optimized_prompt = current_prompt
    if not optimized_news:
        parse_failed = True
    if not score_ok:
        parse_failed = True
        sym_score = 0.0

    on_work = (optimized_news or "").strip() or (original_news or "").strip()
    cleaned_news, used_original = constrain_optimized_news(original_news, on_work)
    if used_original:
        parse_failed = True
        cleaned_news = (original_news or "").strip()

    if parse_failed:
        op_out = (optimized_prompt or current_prompt or "").strip()
        on_out = (original_news or "").strip()
        sym_score = 0.0
        sym_rationale = "parse_failed"
    else:
        op_out = (optimized_prompt or current_prompt or "").strip()
        on_out = cleaned_news.strip()
        sym_rationale = (symbolic_rationale_tag or symbolic_suggestion or "").strip()

    info = {
        "parse_failed": bool(parse_failed),
        "used_original_news_fallback": bool(used_original),
        "symbolic_score": float(sym_score),
        "symbolic_rationale": sym_rationale,
        "symbolic_score_tag_valid": bool(score_ok) and not parse_failed,
    }
    return (
        op_out,
        (symbolic_suggestion or "").strip(),
        on_out,
        float(max(0.0, min(1.0, sym_score))),
        sym_rationale,
        info,
    )


def _coerce_symbolic_score_from_value(val: Any) -> Tuple[float, bool]:
    """从任意值解析 [0,1] 的 symbolic_score，非法与缺失为 (0.0, False)。"""
    if val is None:
        return 0.0, False
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0.0, False
    if 0.0 <= v <= 1.0:
        return v, True
    return 0.0, False


def _looks_like_tagged_symbolic_output(raw: str) -> bool:
    s = (raw or "")
    if not s.strip():
        return False
    sl = s.lower()
    return ("<optimized_news" in sl) or ("<symbolic_score" in sl) or ("<optimized_prompt" in sl)


def _make_dual_optimization_log(
    *,
    news: str,
    raw_output: str,
    op: str,
    on: str,
    ss: str,
    sc: float,
    sr: str,
    parse_info: Dict[str, Any],
    **mode_fields: Any,
) -> Dict[str, Any]:
    """local/api 共用：填充 optimization_log 与 symbolic_style_export（source 后由 _with_symbolic_meta 纠偏）。"""
    pf = bool(parse_info.get("parse_failed", False))
    srw = (news or "").strip() if pf else (on or "").strip()
    log: Dict[str, Any] = {
        "original_news": (news or "").strip(),
        "symbolic_suggestion": (ss or "").strip(),
        "symbolic_score": float(max(0.0, min(1.0, float(sc)))),
        "symbolic_rationale": (sr or "").strip(),
        "symbolic_rewrite_text": srw,
        "used_original_news_fallback": bool(parse_info.get("used_original_news_fallback", False)),
        "parse_failed": pf,
        "symbolic_score_tag_valid": bool(parse_info.get("symbolic_score_tag_valid", False)),
        "raw_output": (raw_output or "")[:8000],
        **mode_fields,
    }
    log["symbolic_style_export"] = build_symbolic_style_export(
        original_text=(news or "").strip(),
        symbolic_rewrite_text=srw,
        symbolic_score=log["symbolic_score"],
        symbolic_rationale=log["symbolic_rationale"],
        parse_failed=pf,
        source="unknown",
    )
    return log


def _reconcile_log_after_constrain(
    news: str,
    optimized_on: str,
    log: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """
    在 robust_validate 之后若再跑 constrain_optimized_news，将 parse_failed / score / rewrite 与
    symbolic_style_export 对齐（不覆盖检测器，仅符号化侧）。
    """
    on2, used = constrain_optimized_news(news, optimized_on)
    pf = bool(log.get("parse_failed", False) or used)
    if pf:
        on2 = (news or "").strip()
        log["symbolic_score"] = 0.0
        log["symbolic_rationale"] = "parse_failed"
        log["parse_failed"] = True
    else:
        log["parse_failed"] = False
    log["used_original_news_fallback"] = bool(log.get("used_original_news_fallback", False) or used)
    log["symbolic_rewrite_text"] = (news if log["parse_failed"] else on2).strip()
    log["original_news"] = (news or "").strip()
    if isinstance(log.get("symbolic_style_export"), dict):
        se = log["symbolic_style_export"]
        se["symbolic_rewrite_text"] = log["symbolic_rewrite_text"]
        se["symbolic_score"] = float(log["symbolic_score"])
        se["symbolic_rationale"] = str(log.get("symbolic_rationale", ""))
        se["parse_failed"] = bool(log["parse_failed"])
    else:
        log["symbolic_style_export"] = build_symbolic_style_export(
            original_text=(news or "").strip(),
            symbolic_rewrite_text=log["symbolic_rewrite_text"],
            symbolic_score=float(log["symbolic_score"]),
            symbolic_rationale=str(log.get("symbolic_rationale", "")),
            parse_failed=bool(log["parse_failed"]),
            source="unknown",
        )
    return (on2 or "").strip(), log


def _enrich_remote_symbolic_log(
    news: str,
    current_prompt: str,
    optimized_prompt: str,
    optimized_news: str,
    optimization_log: Any,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    为 SALF remote 返回补全双输出字段：若 log 中 raw 可解析为带标签输出则走 robust_validate；
    否则用 constrain + 已有字段推断 symbolic_score / parse_failed 等。
    """
    log = copy.deepcopy(optimization_log) if isinstance(optimization_log, dict) else {"raw_log": optimization_log}
    raw = ""
    for k in (
        "raw_output",
        "raw",
        "llm_raw",
        "model_output",
        "full_response",
        "llm_output",
        "response_text",
    ):
        v = log.get(k)
        if isinstance(v, str) and v.strip() and _looks_like_tagged_symbolic_output(v):
            raw = v
            break
    if not raw and isinstance(log.get("raw_log"), str) and _looks_like_tagged_symbolic_output(str(log.get("raw_log", ""))):
        raw = str(log["raw_log"])

    if raw and _looks_like_tagged_symbolic_output(raw):
        op2, ss, on2, sc, sr, pinfo = robust_validate_symbolic_output(
            original_news=news,
            current_prompt=current_prompt,
            raw_output=raw,
        )
        log.update(
            {
                "original_news": (news or "").strip(),
                "symbolic_suggestion": (ss or "").strip(),
                "symbolic_score": float(max(0.0, min(1.0, sc))),
                "symbolic_rationale": (sr or "").strip(),
                "parse_failed": bool(pinfo["parse_failed"]),
                "used_original_news_fallback": bool(pinfo["used_original_news_fallback"]),
                "symbolic_rewrite_text": (news if pinfo["parse_failed"] else (on2 or "").strip()).strip(),
                "symbolic_score_tag_valid": bool(pinfo.get("symbolic_score_tag_valid", False)),
            }
        )
        if "raw_output" not in log or (isinstance(log.get("raw_output"), str) and len(str(log.get("raw_output", ""))) < len(raw)):
            log["raw_output"] = raw[:8000]
        log["symbolic_style_export"] = build_symbolic_style_export(
            original_text=(news or "").strip(),
            symbolic_rewrite_text=log["symbolic_rewrite_text"],
            symbolic_score=float(log["symbolic_score"]),
            symbolic_rationale=str(log.get("symbolic_rationale", "")),
            parse_failed=bool(log["parse_failed"]),
            source="unknown",
        )
        on_ret = (news if pinfo["parse_failed"] else (on2 or "").strip()).strip()
        return (op2 or optimized_prompt or "").strip(), on_ret, log

    if "symbolic_score" in log:
        sc, sc_ok = _coerce_symbolic_score_from_value(log.get("symbolic_score"))
    else:
        # 旧版 SALF remote 无该字段：记 0 分，不按「未解析到分数」计 parse_failed
        sc, sc_ok = 0.0, True
    on2, used = constrain_optimized_news(news, optimized_news)
    prev_pf = bool(log.get("parse_failed", False))
    score_invalid = "symbolic_score" in log and (not sc_ok)
    pf = bool(prev_pf or used or score_invalid)
    if pf:
        sc = 0.0
        on2 = (news or "").strip()
    sr0 = str(log.get("symbolic_rationale", "") or "").strip()
    sr = "parse_failed" if pf else sr0
    log.update(
        {
            "original_news": (news or "").strip(),
            "symbolic_suggestion": str(log.get("symbolic_suggestion", "") or ""),
            "symbolic_score": float(sc),
            "symbolic_rationale": sr,
            "used_original_news_fallback": bool(used or (not sc_ok)),
            "parse_failed": bool(pf),
            "symbolic_rewrite_text": (news if pf else (on2 or "").strip()).strip(),
        }
    )
    if not str(log.get("optimized_prompt", "") or "").strip():
        log["optimized_prompt"] = (optimized_prompt or current_prompt or "").strip()
    log["symbolic_style_export"] = build_symbolic_style_export(
        original_text=(news or "").strip(),
        symbolic_rewrite_text=log["symbolic_rewrite_text"],
        symbolic_score=float(log["symbolic_score"]),
        symbolic_rationale=str(log.get("symbolic_rationale", "")),
        parse_failed=bool(log["parse_failed"]),
        source="unknown",
    )
    return (optimized_prompt or "").strip(), (on2 or "").strip(), log


def _run_symbolic_optimization_local(
    news: str,
    current_prompt: str,
    debate_record: Dict,
    local_model: str,
    device: Optional[str] = None,
    global_stats: Optional[str] = None,
    sample_weight_context: Optional[str] = None,
) -> Tuple[str, str, Dict]:
    import torch

    if device is None:
        device = pick_best_cuda_device(min_free_gb=8.0)

    (model, tokenizer), actual_model = _load_local_qwen(local_model, device)
    if device != "cpu":
        device = str(next(model.parameters()).device)

    prompt = _build_symbolic_instruction_text(
        news, current_prompt, debate_record, global_stats, sample_weight_context
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    op, ss, on, sc, sr, parse_info = robust_validate_symbolic_output(
        original_news=news,
        current_prompt=current_prompt,
        raw_output=text,
    )
    optimization_log = _make_dual_optimization_log(
        news=news,
        raw_output=text,
        op=op,
        on=on,
        ss=ss,
        sc=sc,
        sr=sr,
        parse_info=parse_info,
        mode="local_qwen",
        model_name=actual_model,
        requested_model_name=local_model,
    )
    on_out = (news if parse_info.get("parse_failed") else (on or "")).strip()
    return op, on_out, optimization_log


def _run_symbolic_optimization_api(
    news: str,
    current_prompt: str,
    debate_record: Dict,
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout_sec: float,
    max_tokens: int,
    global_stats: Optional[str] = None,
    sample_weight_context: Optional[str] = None,
) -> Tuple[str, str, Dict]:
    """通过 OpenAI 兼容 API 做符号化改写（与本地路径共享指令与标签解析）。"""
    user_text = _build_symbolic_instruction_text(
        news, current_prompt, debate_record, global_stats, sample_weight_context
    )
    messages = [
        {
            "role": "system",
            "content": "你严格遵守用户要求的 XML 式标签输出，不输出标签以外的整段解释。",
        },
        {"role": "user", "content": user_text},
    ]
    text = _openai_compatible_chat_completion(
        base_url=base_url,
        model=model,
        api_key=api_key,
        messages=messages,
        timeout_sec=timeout_sec,
        max_tokens=max_tokens,
        temperature=0.0,
    ).strip()
    op, ss, on, sc, sr, parse_info = robust_validate_symbolic_output(
        original_news=news,
        current_prompt=current_prompt,
        raw_output=text,
    )
    optimization_log = _make_dual_optimization_log(
        news=news,
        raw_output=text,
        op=op,
        on=on,
        ss=ss,
        sc=sc,
        sr=sr,
        parse_info=parse_info,
        mode="openai_compatible_api",
        model_name=model,
        api_base_url=base_url.rstrip("/"),
    )
    on_out = (news if parse_info.get("parse_failed") else (on or "")).strip()
    return op, on_out, optimization_log


def run_symbolic_optimization(
    news: str,
    current_prompt: str,
    debate_record: Dict,
    llm_model: str,
    generator_model: str,
    global_stats: Optional[str] = None,
    sample_weight_context: Optional[str] = None,
    mode: str = "local",
    remote_model: Optional[str] = None,
    local_model: Optional[str] = None,
    fallback_to_local: bool = True,
    device: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    api_timeout_sec: float = 180.0,
    api_max_tokens: int = 1024,
    strict_symbolic: bool = False,
) -> Tuple[str, str, Dict]:
    """
    统一符号化入口（remote/local/hybrid/auto/api）。
    将辩论式 debate_record（论据）、可选的全局统计 global_stats、
    单条检测/数据摘要 sample_weight_context 一并送入，引导符号化向「拟真、难过检测器」优化。
    辩论不负责 DPO 样本加权；global_stats/sample_weight_context 中的权重字段仅当上游数据提供时存在。

    strict_symbolic=True 且 mode=api 时走 OpenAI 兼容 ``/v1/chat/completions``（与 config 中 api_base_url/api_model/api_key 一致），不经 SALF-main。
    """
    mode = (mode or "local").strip().lower()
    remote_model = (remote_model or llm_model or "").strip() or None
    local_model = _resolve_local_model(local_model, llm_model, generator_model)

    if mode not in {"remote", "local", "hybrid", "auto", "api"}:
        raise ValueError(f"未知 symbolic mode={mode}，可选: remote/local/hybrid/auto/api")

    if strict_symbolic:
        # 严格模式 + API：走 OpenAI 兼容符号化，不经过 SALF-main SymbolicOptimizer
        if mode == "api":
            base = (api_base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
            model = (api_model or llm_model or "deepseek-chat").strip()
            key = _resolve_symbolic_api_key(api_key, api_key_env)
            try:
                out = _run_symbolic_optimization_api(
                    news,
                    current_prompt,
                    debate_record,
                    base_url=base,
                    model=model,
                    api_key=key,
                    timeout_sec=float(api_timeout_sec),
                    max_tokens=int(api_max_tokens),
                    global_stats=global_stats,
                    sample_weight_context=sample_weight_context,
                )
                op, on, log = out
                if not isinstance(log, dict):
                    log = {"raw_log": log}
                log["symbolic_source"] = "openai_compatible_api"
                on, log = _reconcile_log_after_constrain(news, on, log)
                log = _with_symbolic_meta(
                    log,
                    source="api_openai_compatible",
                    mode=mode,
                    is_remote_salf=False,
                    is_fallback=False,
                    llm_model=model,
                    local_model=local_model,
                    parse_failed=bool(log.get("parse_failed", False)),
                )
                return op, on, log
            except Exception as e:
                raise RuntimeError(
                    f"Strict API symbolic failed: OpenAI-compatible symbolic optimization did not complete. "
                    f"base_url={base}, model={model}"
                ) from e
        if mode not in {"remote", "hybrid", "auto"}:
            raise ValueError(
                f"strict_symbolic=True 要求 mode 属于 api/remote/hybrid/auto，当前 mode={mode}"
            )
        model_for_remote = remote_model or llm_model
        if not model_for_remote:
            raise ValueError("strict_symbolic=True 但未提供 remote_model/llm_model")
        try:
            out = _run_symbolic_optimization_remote(
                news,
                current_prompt,
                debate_record,
                model_for_remote,
                generator_model,
                global_stats=global_stats,
                sample_weight_context=sample_weight_context,
            )
        except Exception as e:
            raise RuntimeError(
                f"Strict symbolic failed: remote SALF SymbolicOptimizer was not completed. "
                f"mode={mode}, remote_model={model_for_remote}"
            ) from e
        # 对 remote 补全双输出标签解析 / 或正文污染约束
        op, on, log = out
        if not isinstance(log, dict):
            log = {"raw_log": log}
        op, on, log = _enrich_remote_symbolic_log(news, current_prompt, op, on, log)
        log = _with_symbolic_meta(
            log,
            source="remote_salf",
            mode=mode,
            is_remote_salf=True,
            is_fallback=False,
            llm_model=model_for_remote,
            local_model=local_model,
            parse_failed=bool(log.get("parse_failed", False)),
        )
        return op, on, log

    if mode == "api":
        base = (api_base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
        model = (api_model or llm_model or "deepseek-chat").strip()
        try:
            key = _resolve_symbolic_api_key(api_key, api_key_env)
        except Exception:
            if fallback_to_local:
                out = _run_symbolic_optimization_local(
                    news,
                    current_prompt,
                    debate_record,
                    local_model,
                    device=device,
                    global_stats=global_stats,
                    sample_weight_context=sample_weight_context,
                )
                if isinstance(out[2], dict):
                    out[2]["symbolic_source"] = "local_qwen_fallback_missing_api_key"
                out = (
                    out[0],
                    out[1],
                    _with_symbolic_meta(
                        out[2],
                        source="local_qwen_fallback_missing_api_key",
                        mode=mode,
                        is_remote_salf=False,
                        is_fallback=True,
                        llm_model=model,
                        local_model=local_model,
                        parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
                    ),
                )
                return out
            raise
        try:
            out = _run_symbolic_optimization_api(
                news,
                current_prompt,
                debate_record,
                base_url=base,
                model=model,
                api_key=key,
                timeout_sec=float(api_timeout_sec),
                max_tokens=int(api_max_tokens),
                global_stats=global_stats,
                sample_weight_context=sample_weight_context,
            )
            if isinstance(out[2], dict):
                out[2]["symbolic_source"] = "openai_compatible_api"
            out = (
                out[0],
                out[1],
                _with_symbolic_meta(
                    out[2],
                    source="api_openai_compatible",
                    mode=mode,
                    is_remote_salf=False,
                    is_fallback=False,
                    llm_model=model,
                    local_model=local_model,
                    parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
                ),
            )
            return out
        except Exception:
            if not fallback_to_local:
                raise
            out = _run_symbolic_optimization_local(
                news,
                current_prompt,
                debate_record,
                local_model,
                device=device,
                global_stats=global_stats,
                sample_weight_context=sample_weight_context,
            )
            if isinstance(out[2], dict):
                out[2]["symbolic_source"] = "local_qwen_fallback_api_error"
                out[2]["api_model"] = model
            out = (
                out[0],
                out[1],
                _with_symbolic_meta(
                    out[2],
                    source="local_qwen_fallback_api_error",
                    mode=mode,
                    is_remote_salf=False,
                    is_fallback=True,
                    llm_model=model,
                    local_model=local_model,
                    parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
                ),
            )
            return out

    if mode == "local":
        out = _run_symbolic_optimization_local(
            news,
            current_prompt,
            debate_record,
            local_model,
            device=device,
            global_stats=global_stats,
            sample_weight_context=sample_weight_context,
        )
        return (
            out[0],
            out[1],
            _with_symbolic_meta(
                out[2],
                source="local_qwen",
                mode=mode,
                is_remote_salf=False,
                is_fallback=False,
                llm_model=llm_model,
                local_model=local_model,
                parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
            ),
        )

    if mode == "remote":
        model_for_remote = remote_model or llm_model
        if not model_for_remote:
            raise ValueError("mode=remote 但未提供 remote_model/llm_model")
        out = _run_symbolic_optimization_remote(
            news,
            current_prompt,
            debate_record,
            model_for_remote,
            generator_model,
            global_stats=global_stats,
            sample_weight_context=sample_weight_context,
        )
        op, on, log = out
        if not isinstance(log, dict):
            log = {"raw_log": log}
        op, on, log = _enrich_remote_symbolic_log(news, current_prompt, op, on, log)
        return (
            op,
            on,
            _with_symbolic_meta(
                log,
                source="remote_salf",
                mode=mode,
                is_remote_salf=True,
                is_fallback=False,
                llm_model=model_for_remote,
                local_model=local_model,
                parse_failed=bool(log.get("parse_failed", False)),
            ),
        )

    if mode == "hybrid":
        model_for_remote = remote_model or llm_model
        if model_for_remote:
            try:
                out = _run_symbolic_optimization_remote(
                    news,
                    current_prompt,
                    debate_record,
                    model_for_remote,
                    generator_model,
                    global_stats=global_stats,
                    sample_weight_context=sample_weight_context,
                )
                if isinstance(out[2], dict):
                    out[2]["symbolic_source"] = "remote_salf"
                op, on, log = out
                if not isinstance(log, dict):
                    log = {"raw_log": log}
                op, on, log = _enrich_remote_symbolic_log(news, current_prompt, op, on, log)
                return (
                    op,
                    on,
                    _with_symbolic_meta(
                        log,
                        source="remote_salf",
                        mode=mode,
                        is_remote_salf=True,
                        is_fallback=False,
                        llm_model=model_for_remote,
                        local_model=local_model,
                        parse_failed=bool(log.get("parse_failed", False)),
                    ),
                )
            except Exception:
                if not fallback_to_local:
                    raise
        out = _run_symbolic_optimization_local(
            news,
            current_prompt,
            debate_record,
            local_model,
            device=device,
            global_stats=global_stats,
            sample_weight_context=sample_weight_context,
        )
        if isinstance(out[2], dict):
            out[2]["symbolic_source"] = "local_qwen_fallback"
            out[2]["remote_model"] = model_for_remote
        return (
            out[0],
            out[1],
            _with_symbolic_meta(
                out[2],
                source="local_qwen_fallback",
                mode=mode,
                is_remote_salf=False,
                is_fallback=True,
                llm_model=model_for_remote,
                local_model=local_model,
                parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
            ),
        )

    # auto
    if _looks_like_remote_model(remote_model or llm_model):
        try:
            out = _run_symbolic_optimization_remote(
                news,
                current_prompt,
                debate_record,
                remote_model or llm_model,
                generator_model,
                global_stats=global_stats,
                sample_weight_context=sample_weight_context,
            )
            if isinstance(out[2], dict):
                out[2]["symbolic_source"] = "remote_salf"
            op, on, log = out
            if not isinstance(log, dict):
                log = {"raw_log": log}
            op, on, log = _enrich_remote_symbolic_log(news, current_prompt, op, on, log)
            return (
                op,
                on,
                _with_symbolic_meta(
                    log,
                    source="remote_salf",
                    mode=mode,
                    is_remote_salf=True,
                    is_fallback=False,
                    llm_model=remote_model or llm_model,
                    local_model=local_model,
                    parse_failed=bool(log.get("parse_failed", False)),
                ),
            )
        except Exception:
            if not fallback_to_local:
                raise
            out = _run_symbolic_optimization_local(
                news,
                current_prompt,
                debate_record,
                local_model,
                device=device,
                global_stats=global_stats,
                sample_weight_context=sample_weight_context,
            )
            if isinstance(out[2], dict):
                out[2]["symbolic_source"] = "local_qwen_fallback"
                out[2]["remote_model"] = remote_model or llm_model
            return (
                out[0],
                out[1],
                _with_symbolic_meta(
                    out[2],
                    source="local_qwen_fallback",
                    mode=mode,
                    is_remote_salf=False,
                    is_fallback=True,
                    llm_model=remote_model or llm_model,
                    local_model=local_model,
                    parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
                ),
            )

    out = _run_symbolic_optimization_local(
        news,
        current_prompt,
        debate_record,
        local_model,
        device=device,
        global_stats=global_stats,
        sample_weight_context=sample_weight_context,
    )
    if isinstance(out[2], dict):
        out[2]["symbolic_source"] = "local_qwen"
    return (
        out[0],
        out[1],
        _with_symbolic_meta(
            out[2],
            source="local_qwen",
            mode=mode,
            is_remote_salf=False,
            is_fallback=False,
            llm_model=llm_model,
            local_model=local_model,
            parse_failed=bool(out[2].get("parse_failed", False)) if isinstance(out[2], dict) else False,
        ),
    )


__all__ = [
    "run_symbolic_optimization",
    "clear_local_symbolic_cache",
    "build_symbolic_style_export",
    "robust_validate_symbolic_output",
]


if __name__ == "__main__":
    demo_debate = {
        "summary": "sample",
        "decision": {"win": "positive"},
        "rationale": "text looks casual and realistic",
    }
    print("[SALF Symbolic][SelfTest] local symbolic", flush=True)
    op, on, lg = run_symbolic_optimization(
        news="I love this game lol",
        current_prompt="Generate a tweet like this user.",
        debate_record=demo_debate,
        llm_model="Qwen/Qwen2.5-3B-Instruct",
        generator_model="Qwen/Qwen2.5-3B-Instruct",
        mode="local",
    )
    print(json.dumps({"optimized_prompt": op[:120], "optimized_news": on, "log": lg}, ensure_ascii=False, indent=2))
    print("[SALF Symbolic][SelfTest] invalid xml fallback", flush=True)
    _, _, _, _, _, parse_info = robust_validate_symbolic_output(
        original_news="I love this game lol",
        current_prompt="Generate a tweet like this user.",
        raw_output="以下是优化后的建议：```text\n建议你更正式地表达\n```",
    )
    print(json.dumps(parse_info, ensure_ascii=False, indent=2))

