"""
基于 SALF 的辩论式检测封装模块（供 SALF-EvoBot / SALFEvo-main 使用）。

设计目标：
- 不直接把 SALF 代码复制进 EvoBot，而是在需要时动态导入 SALF 的 `DebateDetector`。
- 尽量避免与当前项目中 `utils/` 等模块发生命名冲突，调用结束后恢复 `sys.modules`。
- 辩论「法官」可选 `mode=api`：走 OpenAI 兼容 HTTPS（如 DeepSeek `https://api.deepseek.com/v1/chat/completions`），密钥用环境变量，勿写入仓库。

SALFEvo-main 约定：
- 辩论模块只负责产生人/机判别过程与结论（`debate_record` 等），供符号化等下游作为论据使用。
- 不在此模块内写入或建议 DPO 训练用的样本权重（例如不设置 `salf_weight`）；DPO 加权若在其它阶段需要，应由检测器或独立训练逻辑完成。

使用方式（示例）：

    from utils.salf_debate import run_salf_debate, salf_is_human

    debate_record, win = run_salf_debate(text, llm_model="gpt-4o-mini-2024-07-18")
    is_human = salf_is_human(text, llm_model="gpt-4o-mini-2024-07-18")
"""

import os
import sys
import copy
import json
import re

from .hf_env import apply_hf_hub_endpoint, resolve_hf_hub_repo_id

apply_hf_hub_endpoint()

from typing import Dict, Tuple, List, Any, Optional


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


def run_salf_debate(news_text: str, llm_model: str) -> Tuple[Dict, str]:
    """
    调用 SALF 的辩论式检测器，对一段文本进行辩论式检测。

    参数：
        news_text: 需要检测的文本内容（可以是推文 / 新闻等）
        llm_model: LLM 模型名称（例如 "gpt-4o-mini-2024-07-18" / "deepseek-chat"）

    返回：
        (debate_record, win)
        - debate_record: SALF 的完整辩论记录字典
        - win: "positive" / "negative"：
            * "positive" 表示判为“真实 / 人类”（正方获胜）
            * "negative" 表示判为“虚假 / 机器人”（反方获胜）
    """
    salf_root = _get_salf_root()
    if not os.path.isdir(salf_root):
        raise ImportError(f"SALF-main 目录不存在，期望路径：{salf_root}")

    # 备份 sys.path 与部分可能冲突的模块
    original_sys_path = list(sys.path)
    # 将 SALF-main 插到最前，确保 import agents / utils 等指向 SALF
    sys.path.insert(0, salf_root)

    # 可能发生名称冲突的模块列表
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

        # 动态导入 SALF 的 DebateDetector
        agents_mod = importlib.import_module("agents")
        DebateDetector = getattr(agents_mod, "DebateDetector")

        detector = DebateDetector(news_topic=news_text, llm_model_names=[llm_model])
        debate_record, win = detector.run()
        return debate_record, win

    finally:
        # 清除 SALF 导入的同名模块
        for name in candidate_modules:
            if name in sys.modules and name not in backup_modules:
                sys.modules.pop(name)

        # 恢复原有模块与 sys.path
        sys.modules.update(backup_modules)
        sys.path = original_sys_path


_REMOTE_MODEL_PREFIXES = ("gpt-", "o1", "o3", "deepseek")
_DEFAULT_LOCAL_QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# 本地辩论用配置指定模型。旧 id Qwen2-3B-Instruct 由 hf_env.resolve_hf_hub_repo_id 映射。
_LOCAL_QWEN_FALLBACK_MODELS: List[str] = []
_LOCAL_QWEN_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def pick_best_cuda_device(min_free_gb: float = 8.0) -> str:
    """
    在多卡环境中选择空闲显存最多的 GPU。
    若无可用 GPU，则返回 cpu。
    """
    try:
        import torch
    except Exception:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    n = int(torch.cuda.device_count())
    if n <= 0:
        return "cpu"

    best_idx = -1
    best_free = -1
    for i in range(n):
        try:
            with torch.cuda.device(i):
                free_b, _ = torch.cuda.mem_get_info()
            if free_b > best_free:
                best_free = free_b
                best_idx = i
        except Exception:
            continue
    if best_idx < 0:
        return "cpu"
    if best_free < float(min_free_gb) * (1024**3):
        print(
            f"[SALF Debate] 警告：最佳 GPU{best_idx} 空闲显存仅 {best_free/(1024**3):.2f}GB (<{min_free_gb}GB)",
            flush=True,
        )
    return f"cuda:{best_idx}"


def _normalize_win_and_label(label_or_text: str) -> Tuple[bool, str, str]:
    s = (label_or_text or "").strip().lower()
    is_human = "human" in s and ("bot" not in s or s.find("human") <= s.find("bot"))
    win = "positive" if is_human else "negative"
    label = "human" if is_human else "bot"
    return is_human, win, label


def _strip_api_json_wrappers(s: str) -> str:
    """
    去掉 API 常返回的 markdown 代码块、前后说明，提高 json.loads 成功率。
    DeepSeek/ChatGPT 等经常输出 ```json ... ``` 或 ``` ... ```，若直接 json.loads(整段) 会全失败 → parse_failed 拉满。
    """
    s = (s or "").strip()
    if not s:
        return s
    # 整段是 ```json\n{...}\n``` 或 ```\n{...}\n```
    m = re.match(r"^```(?:json|JSON)?\s*\n?([\s\S]*?)\n?```\s*$", s.strip())
    if m:
        return m.group(1).strip()
    # 行首是 ``` 但行尾不闭合的片段：剥开头尾 fence
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9]*\s*\n?", "", s)
        s = re.sub(r"\n?```\s*\Z", "", s)
        s = s.strip()
    return s


def _get_chat_completion_text(content) -> str:
    """兼容 OpenAI 新格式：message.content 可为 str 或 list[{type,text}, ...]。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text" and "text" in p:
                out.append(p.get("text") or "")
            elif isinstance(p, str):
                out.append(p)
        return "".join(out)
    if content is None:
        return ""
    return str(content)


_API_USAGE = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}


def reset_api_usage() -> None:
    _API_USAGE["requests"] = 0
    _API_USAGE["prompt_tokens"] = 0
    _API_USAGE["completion_tokens"] = 0


def note_api_usage(payload: Dict[str, Any]) -> None:
    """记录一次 OpenAI 兼容返回中的 usage。无 usage 字段时仍计 1 次请求。"""
    _API_USAGE["requests"] += 1
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return
    _API_USAGE["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    _API_USAGE["completion_tokens"] += int(usage.get("completion_tokens") or 0)


def get_api_usage() -> Dict[str, int]:
    return {
        "requests": int(_API_USAGE["requests"]),
        "prompt_tokens": int(_API_USAGE["prompt_tokens"]),
        "completion_tokens": int(_API_USAGE["completion_tokens"]),
    }


def _http_openai_chat_completions(
    base_url: str,
    model: str,
    api_key: str,
    messages: List[Dict[str, str]],
    timeout_sec: float,
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    """OpenAI 兼容 Chat Completions，返回 assistant 文本内容。"""
    import json as _json
    import urllib.error
    import urllib.request

    root = (base_url or "").strip().rstrip("/")
    if not root:
        raise ValueError("api base_url 为空")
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
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {api_key}",
    }
    referer = (os.environ.get("OPENROUTER_HTTP_REFERER") or "").strip()
    app_title = (os.environ.get("OPENROUTER_APP_TITLE") or "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if app_title:
        headers["X-Title"] = app_title

    data = _json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            payload = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI 兼容 API HTTP {e.code}: {err_body[:800]}") from e

    note_api_usage(payload)
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"OpenAI 兼容 API 返回格式异常: {payload!r}") from e
    return _get_chat_completion_text(content).strip()


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str):
        return None
    s = _strip_api_json_wrappers(text.strip())
    # 先尝试整段 JSON
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    s2 = _strip_api_json_wrappers(s)
    if s2 != s:
        try:
            obj = json.loads(s2)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 再尝试提取首个 {...}（含嵌套 signals 等，用贪婪到最后一处 }）
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _build_fallback_parsed(raw_reply: str) -> Dict[str, Any]:
    is_human, _, label = _normalize_win_and_label(raw_reply)
    return {
        "label": label,
        "score": 1.0 if is_human else 0.0,
        "rationale": raw_reply,
        "signals": {
            "style_naturalness": None,
            "profile_plausibility": None,
            "over_polishing": None,
            "ai_like_patterns": None,
            "social_media_realism": None,
        },
        "parse_failed": True,
    }


def _normalize_judge_result(raw_reply: str) -> Dict[str, Any]:
    obj = _extract_json_object(raw_reply)
    if not isinstance(obj, dict):
        return _build_fallback_parsed(raw_reply)

    label_raw = str(obj.get("label", "")).strip().lower()
    if label_raw not in {"human", "bot"}:
        is_human, _, label_raw = _normalize_win_and_label(label_raw or raw_reply)
    score = obj.get("score", None)
    try:
        score = float(score)
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 1.0 if label_raw == "human" else 0.0
    rationale = str(obj.get("rationale", "")).strip() or raw_reply.strip()
    signals = obj.get("signals", {})
    if not isinstance(signals, dict):
        signals = {}
    normalized_signals = {
        "style_naturalness": signals.get("style_naturalness"),
        "profile_plausibility": signals.get("profile_plausibility"),
        "over_polishing": signals.get("over_polishing"),
        "ai_like_patterns": signals.get("ai_like_patterns"),
        "social_media_realism": signals.get("social_media_realism"),
    }
    return {
        "label": label_raw,
        "score": score,
        "rationale": rationale,
        "signals": normalized_signals,
        "parse_failed": False,
    }


def _normalize_explicit_multi_role_judge(raw: str) -> Dict[str, Any]:
    """
    显式多角色辩论末轮法官 JSON。无法解析或缺关键字段时 parse_failed=True，并带 winner 字段。
    """
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict):
        fb = _build_fallback_parsed(raw)
        fb["winner"] = "negative"
        return fb
    label_raw = str(obj.get("label", "")).strip().lower()
    if label_raw not in {"human", "bot"}:
        is_human, _, lab = _normalize_win_and_label(label_raw or raw)
        label_raw = lab if lab in {"human", "bot"} else "bot"
    is_human = label_raw == "human"
    winner = str(obj.get("winner", "")).strip().lower()
    if winner not in {"positive", "negative"}:
        winner = "positive" if is_human else "negative"
    try:
        score = float(obj.get("score", 0.0))
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 1.0 if is_human else 0.0
    rationale = str(obj.get("rationale", "")).strip() or (raw or "").strip()
    signals = obj.get("signals", {})
    if not isinstance(signals, dict):
        signals = {}
    norm_sig = {
        "style_naturalness": signals.get("style_naturalness"),
        "profile_plausibility": signals.get("profile_plausibility"),
        "over_polishing": signals.get("over_polishing"),
        "ai_like_patterns": signals.get("ai_like_patterns"),
        "social_media_realism": signals.get("social_media_realism"),
    }
    jr = {
        "label": label_raw,
        "score": score,
        "winner": winner,
        "rationale": rationale,
        "signals": norm_sig,
        "parse_failed": False,
    }
    if label_raw not in {"human", "bot"} or winner not in {"positive", "negative"}:
        jr["parse_failed"] = True
    return jr


def _attach_debate_meta(
    debate_record: Dict[str, Any],
    *,
    source: str,
    mode: str,
    is_full_salf_debate: bool,
    is_fallback: bool,
    llm_model: Optional[str],
    local_model: Optional[str],
) -> Dict[str, Any]:
    rec = copy.deepcopy(debate_record) if isinstance(debate_record, dict) else {"raw_record": debate_record}
    parse_failed = False
    if isinstance(rec, dict):
        parse_failed = bool(rec.get("parse_failed", False))
        if not parse_failed and isinstance(rec.get("judge_result"), dict):
            parse_failed = bool(rec["judge_result"].get("parse_failed", False))
    rec["debate_meta"] = {
        "source": source,
        "mode": mode,
        "is_full_salf_debate": bool(is_full_salf_debate),
        "is_fallback": bool(is_fallback),
        "llm_model": llm_model,
        "local_model": local_model,
        "parse_failed": bool(parse_failed),
    }
    return rec


def clear_local_debate_qwen_cache() -> None:
    """
    释放本地 Qwen 辩论缓存（human_gate / local 模式会在父进程常驻模型）。
    避免门控结束后仍占大量显存，使 get_free_gpus 误判「无空闲 GPU」→ 推文重写退化为单进程串行。
    """
    import gc

    global _LOCAL_QWEN_CACHE
    _LOCAL_QWEN_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _looks_like_remote_model(model_name: Optional[str]) -> bool:
    if not model_name or not isinstance(model_name, str):
        return False
    lowered = model_name.lower().strip()
    return lowered.startswith(_REMOTE_MODEL_PREFIXES)


def _resolve_local_model_name(local_model: Optional[str], llm_model: Optional[str]) -> str:
    # 若配置未给 local_model，且 llm_model 像远程模型名，则回退到本地默认 Qwen
    if isinstance(local_model, str) and local_model.strip():
        return resolve_hf_hub_repo_id(local_model.strip()) or local_model.strip()
    if isinstance(llm_model, str) and llm_model.strip() and not _looks_like_remote_model(llm_model):
        return resolve_hf_hub_repo_id(llm_model.strip()) or llm_model.strip()
    return _DEFAULT_LOCAL_QWEN_MODEL


def salf_is_human(news_text: str, llm_model: str) -> bool:
    """
    基于 SALF 辩论结果，给出一个“是否为人类/真实内容”的二值判断。

    返回：
        True  表示 SALF 判为“正方获胜” → 更像真实 / 人类；
        False 表示 SALF 判为“反方获胜” → 更像虚假 / 机器人。
    """
    _, win = run_salf_debate(news_text, llm_model=llm_model)
    return win == "positive"


def annotate_samples_with_salf(
    samples: List[Dict[str, Any]],
    llm_model: str,
    text_field: str = "chosen",
    mode: str = "auto",
    remote_model: Optional[str] = None,
    local_model: Optional[str] = None,
    fallback_to_local: bool = True,
    device: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    api_timeout_sec: float = 120.0,
    strict_debate: bool = False,
) -> List[Dict[str, Any]]:
    """
    对一批样本使用 SALF 做辩论式检测，写入可供符号化使用的论据（含完整 debate_record）。

    设计假设：
    - 输入 samples 的每个元素至少包含 prompt/chosen/rejected 等；对 `text_field` 指定字段调用辩论。

    输出（原地修改每个 sample）：
    - "debate_record": dict | None — 完整辩论记录，供符号化模块消费
    - "salf_is_human": bool | None
    - "salf_label": "human" | "bot" | "unknown"

    不写入 salf_weight，不参与 DPO 样本加权。
    """
    fail_cnt = 0
    fallback_cnt = 0
    full_salf_cnt = 0
    for i, sample in enumerate(samples):
        text = sample.get(text_field, "")
        if not isinstance(text, str) or not text.strip():
            sample["debate_record"] = None
            sample["salf_is_human"] = None
            sample["salf_label"] = "unknown"
            sample["debate_source"] = "none"
            continue

        try:
            debate_record, win, source = run_salf_debate_with_mode(
                text,
                mode=mode,
                llm_model=llm_model,
                remote_model=remote_model,
                local_model=local_model,
                fallback_to_local=fallback_to_local,
                device=device,
                api_base_url=api_base_url,
                api_model=api_model,
                api_key=api_key,
                api_key_env=api_key_env,
                api_timeout_sec=api_timeout_sec,
                strict_debate=strict_debate,
            )
            is_human = win == "positive"
        except Exception as e:
            print(f"[SALF Debate] 样本 {i} 调用失败：{e}")
            sample["debate_record"] = None
            sample["salf_is_human"] = None
            sample["salf_label"] = "unknown"
            sample["debate_error"] = str(e)
            sample["debate_source"] = "error"
            fail_cnt += 1
            continue

        sample["debate_record"] = debate_record
        sample["salf_is_human"] = is_human
        sample["salf_label"] = "human" if is_human else "bot"
        sample["debate_source"] = source
        if "fallback" in str(source):
            fallback_cnt += 1
        if isinstance(debate_record, dict):
            meta = debate_record.get("debate_meta", {})
            if isinstance(meta, dict) and bool(meta.get("is_full_salf_debate", False)):
                full_salf_cnt += 1

    print(
        f"[SALF Debate] annotate 完成: total={len(samples)}, failed={fail_cnt}, "
        f"fallback={fallback_cnt}, full_salf={full_salf_cnt}",
        flush=True,
    )

    return samples


def _resolve_openai_compatible_api_key(api_key: Optional[str], api_key_env: str) -> str:
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    env = (api_key_env or "DEEPSEEK_API_KEY").strip() or "DEEPSEEK_API_KEY"
    v = os.environ.get(env, "")
    if not v:
        raise ValueError(
            f"辩论式 API 法官需要密钥：请设置环境变量 {env}（勿将密钥写入 config.json 以免入库）。"
        )
    return v


def run_openai_compatible_api_debate(
    news_text: str,
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout_sec: float = 120.0,
) -> Tuple[Dict, str]:
    """
    使用 OpenAI 兼容的 Chat Completions HTTP 接口做单条 human-likeness 判别（单法官）。
    适用于 DeepSeek：基址一般为 https://api.deepseek.com ，模型 deepseek-chat 。
    返回 (debate_record, win)，win 与 SALF 一致为 \"positive\" / \"negative\"。
    """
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

    text = news_text if isinstance(news_text, str) else str(news_text)
    user_content = (
        "你是社交媒体文本鉴别法官。请判断给定文本是更像真实人类用户，还是机器人/LLM 生成。\n"
        "请只输出 JSON，不要输出额外解释：\n"
        "{\n"
        '  "label": "human" or "bot",\n'
        '  "score": 0.0-1.0,\n'
        '  "rationale": "short reason",\n'
        '  "signals": {\n'
        '    "style_naturalness": 0-5,\n'
        '    "profile_plausibility": 0-5,\n'
        '    "over_polishing": 0-5,\n'
        '    "ai_like_patterns": 0-5,\n'
        '    "social_media_realism": 0-5\n'
        "  }\n"
        "}\n\n"
        "文本：\n"
        + text.strip()[:8000]
    )
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你只输出合法 JSON，不要输出 JSON 以外内容。",
            },
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        # 法官需输出完整 JSON（含 signals）；过短会截断；部分模型在代码块里输出更占 token。
        "max_tokens": 1024,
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
        raise RuntimeError(f"API 法官 HTTP {e.code}: {err_body[:800]}") from e

    note_api_usage(payload)
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"API 法官返回格式异常: {payload!r}") from e

    raw = _get_chat_completion_text(content).strip()
    parsed = _normalize_judge_result(raw)
    is_human = parsed.get("label") == "human"
    win = "positive" if is_human else "negative"
    debate_record = {
        "mode": "openai_compatible_api",
        "api_base_url": root,
        "model": model,
        "raw_reply": raw,
        "summary": "OpenAI-compatible single-judge (human-likeness JSON judge)",
        "judge_result": parsed,
        "decision": {"win": win, "is_human": bool(is_human)},
    }
    return debate_record, win


def run_explicit_multi_role_debate(
    news_text: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    timeout_sec: float = 120.0,
) -> Tuple[Dict[str, Any], str]:
    """
    显式多角色 API 辩论：正反方开场 → 质询/反驳 → 正反结辩 → 法官 JSON 裁决。
    返回 (debate_record, win)，win 为 \"positive\" / \"negative\"。
    """
    root = (base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
    m = (model or "deepseek-chat").strip()
    key = _resolve_openai_compatible_api_key(api_key, api_key_env)
    text = (news_text if isinstance(news_text, str) else str(news_text)).strip()
    topic = text[:8000]

    sys_pos = (
        "You are the POSITIVE debater. Your position: the given social media text is more likely written by a "
        "REAL HUMAN user (organic, natural). Provide persuasive reasoning. Respond in the same language as the text when possible."
    )
    sys_neg = (
        "You are the NEGATIVE debater. Your position: the text is more likely BOT-like or AI/LLM generated "
        "(inauthentic, synthetic patterns). Provide persuasive reasoning. Respond in the same language as the text when possible."
    )

    # Stage 1 — Positive opening
    positive_opening_statement = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_pos},
            {
                "role": "user",
                "content": (
                    "Stage 1 — Positive Opening Statement.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Argue why this looks like a real human / authentic user. Give clear supporting reasons."
                ),
            },
        ],
        timeout_sec,
        max_tokens=1400,
        temperature=0.35,
    )

    # Stage 2 — Negative opening
    negative_opening_statement = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_neg},
            {
                "role": "user",
                "content": (
                    "Stage 2 — Negative Opening Statement.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Argue why this looks bot-like or AI-generated. Give clear supporting reasons."
                ),
            },
        ],
        timeout_sec,
        max_tokens=1400,
        temperature=0.35,
    )

    # Stage 3 — Negative question + rebuttal against positive opening
    negative_question_and_rebuttal = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_neg},
            {
                "role": "user",
                "content": (
                    "Stage 3 — Negative Question and Rebuttal.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Here is the positive opening you must challenge:\n---\n"
                    f"{positive_opening_statement[:6000]}\n---\n"
                    "Ask pointed questions about the positive side and rebut their arguments."
                ),
            },
        ],
        timeout_sec,
        max_tokens=1600,
        temperature=0.35,
    )

    # Stage 4 — Positive rebuttal
    positive_rebuttal = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_pos},
            {
                "role": "user",
                "content": (
                    "Stage 4 — Positive Rebuttal.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Your earlier opening:\n---\n"
                    f"{positive_opening_statement[:4000]}\n---\n"
                    "Negative opening:\n---\n"
                    f"{negative_opening_statement[:4000]}\n---\n"
                    "Negative question/rebuttal:\n---\n"
                    f"{negative_question_and_rebuttal[:6000]}\n---\n"
                    "Respond to the negative side and defend the human-likeness position."
                ),
            },
        ],
        timeout_sec,
        max_tokens=1600,
        temperature=0.35,
    )

    # Stage 5 — Closing statements (two calls)
    positive_closing_statement = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_pos},
            {
                "role": "user",
                "content": (
                    "Stage 5a — Positive Closing Statement.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Summarize why the text is human-like in a concise closing paragraph."
                ),
            },
        ],
        timeout_sec,
        max_tokens=900,
        temperature=0.25,
    )
    negative_closing_statement = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": sys_neg},
            {
                "role": "user",
                "content": (
                    "Stage 5b — Negative Closing Statement.\n"
                    f"TEXT:\n---\n{topic}\n---\n"
                    "Summarize why the text is bot/AI-like in a concise closing paragraph."
                ),
            },
        ],
        timeout_sec,
        max_tokens=900,
        temperature=0.25,
    )

    # Stage 6 — Judge
    transcript = (
        f"[TOPIC]\n{topic}\n\n"
        f"[POSITIVE_OPENING]\n{positive_opening_statement}\n\n"
        f"[NEGATIVE_OPENING]\n{negative_opening_statement}\n\n"
        f"[NEGATIVE_QUESTION_AND_REBUTTAL]\n{negative_question_and_rebuttal}\n\n"
        f"[POSITIVE_REBUTTAL]\n{positive_rebuttal}\n\n"
        f"[POSITIVE_CLOSING]\n{positive_closing_statement}\n\n"
        f"[NEGATIVE_CLOSING]\n{negative_closing_statement}\n"
    )
    judge_system = (
        "You are the impartial JUDGE. Read the full debate transcript about whether a social media TEXT is "
        "human-written or bot/AI-like. Output ONE JSON object ONLY, no markdown fences, no extra text. "
        "Schema:\n"
        "{\n"
        '  "label": "human" or "bot",\n'
        '  "score": 0.0-1.0,\n'
        '  "winner": "positive" or "negative",\n'
        '  "rationale": "concise final reasoning",\n'
        '  "signals": {\n'
        '    "style_naturalness": 0-5,\n'
        '    "profile_plausibility": 0-5,\n'
        '    "over_polishing": 0-5,\n'
        '    "ai_like_patterns": 0-5,\n'
        '    "social_media_realism": 0-5\n'
        "  }\n"
        "}\n"
        'Use "positive" winner if the text is more likely human; "negative" if more likely bot/AI.'
    )
    judge_raw = _http_openai_chat_completions(
        root,
        m,
        key,
        [
            {"role": "system", "content": judge_system},
            {
                "role": "user",
                "content": (
                    "Debate transcript (decide human vs bot for the original TEXT):\n\n"
                    f"{transcript[:12000]}"
                ),
            },
        ],
        timeout_sec,
        max_tokens=1200,
        temperature=0.0,
    )

    judge_result = _normalize_explicit_multi_role_judge(judge_raw)
    parse_failed = bool(judge_result.get("parse_failed", True))
    win = str(judge_result.get("winner", "")).strip().lower()
    if win not in {"positive", "negative"}:
        win = "positive" if judge_result.get("label") == "human" else "negative"
    is_human = judge_result.get("label") == "human"

    debate_record: Dict[str, Any] = {
        "mode": "explicit_multi_role_debate",
        "topic_text": topic,
        "positive_opening_statement": positive_opening_statement,
        "negative_opening_statement": negative_opening_statement,
        "negative_question_and_rebuttal": negative_question_and_rebuttal,
        "positive_rebuttal": positive_rebuttal,
        "positive_closing_statement": positive_closing_statement,
        "negative_closing_statement": negative_closing_statement,
        "judge_raw": judge_raw,
        "judge_result": judge_result,
        "decision": {
            "win": win,
            "is_human": bool(is_human),
        },
        "parse_failed": parse_failed,
    }
    return debate_record, win


def _local_qwen_judge(
    text: str,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int = 180,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    使用本地 Qwen 模型做 human-likeness 单法官判断（JSON 输出）。
    返回：(is_human, raw_reply, parsed_dict)
    """
    prompt = (
        "你是社交媒体文本鉴别法官。请判断给定文本更像真实人类用户，还是机器人/LLM 生成。\n"
        "请只输出 JSON，不要输出额外解释：\n"
        "{\n"
        '  "label": "human" or "bot",\n'
        '  "score": 0.0-1.0,\n'
        '  "rationale": "short reason",\n'
        '  "signals": {\n'
        '    "style_naturalness": 0-5,\n'
        '    "profile_plausibility": 0-5,\n'
        '    "over_polishing": 0-5,\n'
        '    "ai_like_patterns": 0-5,\n'
        '    "social_media_realism": 0-5\n'
        "  }\n"
        "}\n\n"
        "文本：\n{}\n答案：".format(text.strip()[:1200])
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with __import__("torch").no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    parsed = _normalize_judge_result(reply)
    is_human = parsed.get("label") == "human"
    return is_human, reply, parsed


def _load_qwen_model_and_tokenizer(model_name: str, device: str):
    """加载 Qwen 模型与 tokenizer，使用当前 HF_ENDPOINT（见 utils.hf_env）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs = {
        "torch_dtype": torch.float16 if device != "cpu" else torch.float32,
    }
    if device != "cpu":
        model_kwargs["device_map"] = {"": device}
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print(
        f"[Local Qwen Debate] 从 Hub 加载成功，endpoint={os.environ.get('HF_ENDPOINT', '')}",
        flush=True,
    )
    return model, tokenizer


def _get_cached_qwen_model_and_tokenizer(model_name: str, device: str):
    model_name = resolve_hf_hub_repo_id(model_name) or model_name
    cache_key = (model_name, device)
    if cache_key in _LOCAL_QWEN_CACHE:
        model, tokenizer = _LOCAL_QWEN_CACHE[cache_key]
        return model, tokenizer, model_name
    tried = []
    candidate_models = [model_name] + [m for m in _LOCAL_QWEN_FALLBACK_MODELS if m != model_name]
    last_err = None
    for candidate in candidate_models:
        tried.append(candidate)
        try:
            model, tokenizer = _load_qwen_model_and_tokenizer(candidate, device)
            _LOCAL_QWEN_CACHE[(candidate, device)] = (model, tokenizer)
            # 别名缓存：请求模型名也映射到实际可用模型，避免后续重复下载/加载
            _LOCAL_QWEN_CACHE[(model_name, device)] = (model, tokenizer)
            return model, tokenizer, candidate
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"本地 Qwen 加载失败，尝试模型={tried}，最后错误：{last_err}")


def run_local_qwen_debate(
    news_text: str,
    model_name: str = _DEFAULT_LOCAL_QWEN_MODEL,
    device: str = None,
) -> Tuple[Dict, str]:
    """
    单条文本本地辩论（轻量版）：用本地 Qwen 做 human/bot 判别，并构造 debate_record。
    返回格式与 run_salf_debate 对齐：(debate_record, win)。
    """
    import torch

    if device is None:
        device = pick_best_cuda_device(min_free_gb=8.0)
    model, tokenizer, actual_model = _get_cached_qwen_model_and_tokenizer(model_name, device)
    if device == "cpu":
        model = model.to("cpu")
    else:
        device = str(next(model.parameters()).device)

    is_human, raw_reply, parsed = _local_qwen_judge(news_text, model, tokenizer, device)
    win = "positive" if is_human else "negative"
    debate_record = {
        "mode": "local_qwen",
        "model_name": actual_model,
        "requested_model_name": model_name,
        "raw_reply": raw_reply,
        "summary": "Local Qwen single-judge fallback result",
        "judge_result": parsed,
        "decision": {
            "win": win,
            "is_human": bool(is_human),
        },
    }
    return debate_record, win


def run_salf_debate_with_mode(
    news_text: str,
    mode: str = "auto",
    llm_model: Optional[str] = None,
    remote_model: Optional[str] = None,
    local_model: Optional[str] = None,
    fallback_to_local: bool = True,
    device: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    api_timeout_sec: float = 120.0,
    strict_debate: bool = False,
) -> Tuple[Dict, str, str]:
    """
    统一辩论入口，支持 remote/local/hybrid/auto/api/debate_api。
    仅产出人/机判别与 debate_record，不写 DPO 样本权重。

    返回:
        (debate_record, win, source)
        - source 便于日志区分：remote_salf / explicit_multi_role_api /
          api_openai_compatible_single_judge / local_qwen_single_judge（is_fallback 见 debate_meta）
        strict_debate=True 且 mode=api 时为单法官 OpenAI 兼容路径（不经 SALF-main）；
        mode=debate_api 为显式多角色 API 辩论。
    """
    mode = (mode or "auto").strip().lower()
    remote_model = (remote_model or llm_model or "").strip() or None
    local_model = _resolve_local_model_name(local_model, llm_model)

    if mode == "debate_api":
        base = (api_base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
        m = (api_model or llm_model or "deepseek-chat").strip()
        key = _resolve_openai_compatible_api_key(api_key, api_key_env)
        print(
            f"[SALF Debate] path=explicit_multi_role_api base_url={base} model={m}",
            flush=True,
        )
        try:
            record, win = run_explicit_multi_role_debate(
                news_text,
                base_url=base,
                model=m,
                api_key=key,
                api_key_env=api_key_env,
                timeout_sec=float(api_timeout_sec),
            )
        except Exception as e:
            if strict_debate:
                raise RuntimeError(
                    f"explicit_multi_role_api 调用失败（strict_debate=True）: {e}"
                ) from e
            if not fallback_to_local:
                raise
            print(
                f"[SALF Debate] explicit_multi_role_api 异常，回退 -> local_qwen_single_judge: {e}",
                flush=True,
            )
            record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
            marked = copy.deepcopy(record)
            marked["fallback_from_explicit_multi_role"] = True
            marked["explicit_multi_role_error"] = str(e)
            marked = _attach_debate_meta(
                marked,
                source="local_qwen_single_judge",
                mode="debate_api",
                is_full_salf_debate=False,
                is_fallback=True,
                llm_model=m,
                local_model=local_model,
            )
            return marked, win, "local_qwen_single_judge"

        parse_failed = bool(record.get("parse_failed", False)) or bool(
            (record.get("judge_result") or {}).get("parse_failed", False)
        )
        if parse_failed:
            print(
                f"[SALF Debate] explicit_multi_role_api judge parse_failed={parse_failed} strict_debate={strict_debate}",
                flush=True,
            )
            if strict_debate:
                raise RuntimeError(
                    "explicit_multi_role_api：法官 JSON 不可解析或字段非法（strict_debate=True）"
                )
            print(
                "[SALF Debate] fallback -> api_openai_compatible_single_judge（单法官）",
                flush=True,
            )
            rec2, win2 = run_openai_compatible_api_debate(
                news_text,
                base_url=base,
                model=m,
                api_key=key,
                timeout_sec=float(api_timeout_sec),
            )
            rec2 = copy.deepcopy(rec2)
            rec2["fallback_from_explicit_multi_role"] = True
            rec2["fallback_reason"] = "judge_json_parse_failed"
            rec2 = _attach_debate_meta(
                rec2,
                source="api_openai_compatible_single_judge",
                mode="debate_api",
                is_full_salf_debate=False,
                is_fallback=True,
                llm_model=m,
                local_model=local_model,
            )
            return rec2, win2, "api_openai_compatible_single_judge"

        record = _attach_debate_meta(
            record,
            source="explicit_multi_role_api",
            mode="debate_api",
            is_full_salf_debate=True,
            is_fallback=False,
            llm_model=m,
            local_model=local_model,
        )
        return record, win, "explicit_multi_role_api"

    if mode not in {"auto", "remote", "local", "hybrid", "api"}:
        raise ValueError(f"未知 salf_debate mode={mode}，可选: auto/remote/local/hybrid/api/debate_api")

    if strict_debate:
        # 严格模式 + API：走 config 中的 OpenAI 兼容端点（如 DeepSeek），不经过 SALF-main 的 gpt 路由
        if mode == "api":
            base = (api_base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
            model = (api_model or llm_model or "deepseek-chat").strip()
            key = _resolve_openai_compatible_api_key(api_key, api_key_env)
            try:
                record, win = run_openai_compatible_api_debate(
                    news_text,
                    base_url=base,
                    model=model,
                    api_key=key,
                    timeout_sec=float(api_timeout_sec),
                )
                record = _attach_debate_meta(
                    record,
                    source="api_openai_compatible_single_judge",
                    mode=mode,
                    is_full_salf_debate=False,
                    is_fallback=False,
                    llm_model=model,
                    local_model=local_model,
                )
                parse_failed = bool((record.get("judge_result") or {}).get("parse_failed", False))
                if parse_failed:
                    raise RuntimeError(
                        "single-judge JSON 无法解析。strict_debate=True，不使用关键词 fallback，该样本不进入门控。"
                    )
                print(
                    "[SALF Debate] path=api_openai_compatible_single_judge (strict, single-judge JSON)",
                    flush=True,
                )
                return record, win, "api_openai_compatible_single_judge"
            except Exception as e:
                raise RuntimeError(
                    f"Strict API debate failed: OpenAI-compatible judge did not return a valid result. "
                    f"base_url={base}, model={model}"
                ) from e
        if mode not in {"remote", "hybrid", "auto"}:
            raise ValueError(
                f"strict_debate=True 要求 mode 属于 api/remote/hybrid/auto，当前 mode={mode}"
            )
        model_for_remote = remote_model or llm_model
        if not model_for_remote:
            raise ValueError("strict_debate=True 但未提供 remote_model/llm_model")
        try:
            record, win = run_salf_debate(news_text, llm_model=model_for_remote)
            record = _attach_debate_meta(
                record,
                source="remote_salf",
                mode=mode,
                is_full_salf_debate=True,
                is_fallback=False,
                llm_model=model_for_remote,
                local_model=local_model,
            )
            print("[SALF Debate] path=remote_salf (SALF-main DebateDetector)", flush=True)
            return record, win, "remote_salf"
        except Exception as e:
            raise RuntimeError(
                f"Strict SALF debate failed: true multi-role SALF debate was not completed. "
                f"mode={mode}, remote_model={model_for_remote}"
            ) from e

    if mode == "api":
        base = (api_base_url or os.environ.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").strip().rstrip("/")
        model = (api_model or llm_model or "deepseek-chat").strip()
        try:
            key = _resolve_openai_compatible_api_key(api_key, api_key_env)
        except Exception:
            if fallback_to_local:
                record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
                marked = copy.deepcopy(record)
                marked["fallback_from_api"] = True
                marked["api_error"] = "missing_api_key"
                marked = _attach_debate_meta(
                    marked,
                    source="api_openai_compatible_single_judge",
                    mode=mode,
                    is_full_salf_debate=False,
                    is_fallback=True,
                    llm_model=model,
                    local_model=local_model,
                )
                print(
                    "[SALF Debate] path=api_openai_compatible_single_judge (fallback: missing API key -> local)",
                    flush=True,
                )
                return marked, win, "api_openai_compatible_single_judge"
            raise
        try:
            record, win = run_openai_compatible_api_debate(
                news_text,
                base_url=base,
                model=model,
                api_key=key,
                timeout_sec=float(api_timeout_sec),
            )
            record = _attach_debate_meta(
                record,
                source="api_openai_compatible_single_judge",
                mode=mode,
                is_full_salf_debate=False,
                is_fallback=False,
                llm_model=model,
                local_model=local_model,
            )
            print(
                "[SALF Debate] path=api_openai_compatible_single_judge (single-judge JSON)",
                flush=True,
            )
            return record, win, "api_openai_compatible_single_judge"
        except Exception:
            if not fallback_to_local:
                raise
            record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
            marked = copy.deepcopy(record)
            marked["fallback_from_api"] = True
            marked["api_model"] = model
            marked = _attach_debate_meta(
                marked,
                source="api_openai_compatible_single_judge",
                mode=mode,
                is_full_salf_debate=False,
                is_fallback=True,
                llm_model=model,
                local_model=local_model,
            )
            print(
                "[SALF Debate] path=api_openai_compatible_single_judge (fallback: API error -> local)",
                flush=True,
            )
            return marked, win, "api_openai_compatible_single_judge"

    if mode == "local":
        record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
        record = _attach_debate_meta(
            record,
            source="local_qwen_single_judge",
            mode=mode,
            is_full_salf_debate=False,
            is_fallback=False,
            llm_model=llm_model,
            local_model=local_model,
        )
        print(
            "[SALF Debate] path=local_qwen_single_judge",
            flush=True,
        )
        return record, win, "local_qwen_single_judge"

    if mode == "remote":
        model_for_remote = remote_model or llm_model
        if not model_for_remote:
            raise ValueError("mode=remote 但未提供 remote_model/llm_model")
        record, win = run_salf_debate(news_text, llm_model=model_for_remote)
        record = _attach_debate_meta(
            record,
            source="remote_salf",
            mode=mode,
            is_full_salf_debate=True,
            is_fallback=False,
            llm_model=model_for_remote,
            local_model=local_model,
        )
        print("[SALF Debate] path=remote_salf (SALF-main DebateDetector)", flush=True)
        return record, win, "remote_salf"

    if mode == "hybrid":
        model_for_remote = remote_model or llm_model
        if model_for_remote:
            try:
                record, win = run_salf_debate(news_text, llm_model=model_for_remote)
                record = _attach_debate_meta(
                    record,
                    source="remote_salf",
                    mode=mode,
                    is_full_salf_debate=True,
                    is_fallback=False,
                    llm_model=model_for_remote,
                    local_model=local_model,
                )
                print(
                    "[SALF Debate] path=remote_salf (SALF-main DebateDetector)",
                    flush=True,
                )
                return record, win, "remote_salf"
            except Exception:
                if not fallback_to_local:
                    raise
                record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
                # 标记来源，后续可统计 fallback 比例
                marked = copy.deepcopy(record)
                marked["fallback_from_remote"] = True
                marked["remote_model"] = model_for_remote
                marked = _attach_debate_meta(
                    marked,
                    source="local_qwen_single_judge",
                    mode=mode,
                    is_full_salf_debate=False,
                    is_fallback=True,
                    llm_model=model_for_remote,
                    local_model=local_model,
                )
                print(
                    "[SALF Debate] path=local_qwen_single_judge (fallback: remote_salf failed)",
                    flush=True,
                )
                return marked, win, "local_qwen_single_judge"
        # hybrid 但没配 remote_model：直接走本地
        record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
        record = _attach_debate_meta(
            record,
            source="local_qwen_single_judge",
            mode=mode,
            is_full_salf_debate=False,
            is_fallback=False,
            llm_model=llm_model,
            local_model=local_model,
        )
        print("[SALF Debate] path=local_qwen_single_judge", flush=True)
        return record, win, "local_qwen_single_judge"

    # auto: llm_model 看起来是远程模型就走 remote，否则走 local
    if _looks_like_remote_model(remote_model or llm_model):
        model_for_remote = remote_model or llm_model
        if model_for_remote:
            try:
                record, win = run_salf_debate(news_text, llm_model=model_for_remote)
                record = _attach_debate_meta(
                    record,
                    source="remote_salf",
                    mode=mode,
                    is_full_salf_debate=True,
                    is_fallback=False,
                    llm_model=model_for_remote,
                    local_model=local_model,
                )
                print(
                    "[SALF Debate] path=remote_salf (SALF-main DebateDetector)",
                    flush=True,
                )
                return record, win, "remote_salf"
            except Exception:
                if not fallback_to_local:
                    raise
                record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
                marked = copy.deepcopy(record)
                marked["fallback_from_remote"] = True
                marked["remote_model"] = model_for_remote
                marked = _attach_debate_meta(
                    marked,
                    source="local_qwen_single_judge",
                    mode=mode,
                    is_full_salf_debate=False,
                    is_fallback=True,
                    llm_model=model_for_remote,
                    local_model=local_model,
                )
                print(
                    "[SALF Debate] path=local_qwen_single_judge (fallback: remote_salf failed)",
                    flush=True,
                )
                return marked, win, "local_qwen_single_judge"

    record, win = run_local_qwen_debate(news_text, model_name=local_model, device=device)
    record = _attach_debate_meta(
        record,
        source="local_qwen_single_judge",
        mode=mode,
        is_full_salf_debate=False,
        is_fallback=False,
        llm_model=llm_model,
        local_model=local_model,
    )
    print("[SALF Debate] path=local_qwen_single_judge", flush=True)
    return record, win, "local_qwen_single_judge"


def annotate_samples_with_local_qwen(
    samples: List[Dict[str, Any]],
    model_name: str = _DEFAULT_LOCAL_QWEN_MODEL,
    text_field: str = "chosen",
    device: str = None,
) -> List[Dict[str, Any]]:
    """
    使用本地 Qwen 对指定字段做 human/bot 判别，并写入 debate_record 供符号化使用。

    不依赖 SALF-main；不写入 salf_weight，不参与 DPO 样本加权。
    """
    import torch

    if device is None:
        device = pick_best_cuda_device(min_free_gb=8.0)
    print(f"[Local Qwen Debate] 加载模型 {model_name} ...", flush=True)
    model, tokenizer = _load_qwen_model_and_tokenizer(model_name, device)
    if device == "cpu":
        model = model.to("cpu")
    else:
        device = str(next(model.parameters()).device)
    print(f"[Local Qwen Debate] 开始对 {len(samples)} 条样本做 human/bot 判断...", flush=True)

    resolved_name = resolve_hf_hub_repo_id(model_name.strip()) if isinstance(model_name, str) else model_name
    fail_cnt = 0
    fallback_cnt = 0
    full_salf_cnt = 0
    for i, sample in enumerate(samples):
        text = sample.get(text_field, "")
        if not isinstance(text, str) or not text.strip():
            sample["debate_record"] = None
            sample["salf_is_human"] = None
            sample["salf_label"] = "unknown"
            sample["debate_source"] = "none"
            continue
        try:
            is_human, raw_reply, parsed = _local_qwen_judge(text, model, tokenizer, device)
        except Exception as e:
            print(f"[Local Qwen Debate] 样本 {i} 调用失败：{e}")
            sample["debate_record"] = None
            sample["salf_is_human"] = None
            sample["salf_label"] = "unknown"
            sample["debate_error"] = str(e)
            sample["debate_source"] = "local_qwen"
            fail_cnt += 1
            continue
        win = "positive" if is_human else "negative"
        rec = {
            "mode": "local_qwen",
            "model_name": resolved_name or model_name,
            "requested_model_name": model_name,
            "raw_reply": raw_reply,
            "judge_result": parsed,
            "summary": "Local Qwen single-judge (batch annotate)",
            "decision": {"win": win, "is_human": bool(is_human)},
        }
        rec = _attach_debate_meta(
            rec,
            source="local_qwen",
            mode="local",
            is_full_salf_debate=False,
            is_fallback=False,
            llm_model=None,
            local_model=resolved_name or model_name,
        )
        sample["debate_record"] = rec
        sample["salf_is_human"] = is_human
        sample["salf_label"] = "human" if is_human else "bot"
        sample["debate_source"] = "local_qwen"
        fallback_cnt += 0
        full_salf_cnt += 0
        if (i + 1) % 10 == 0 or (i + 1) == len(samples):
            print(f"[Local Qwen Debate] 已处理 {i + 1}/{len(samples)} 条", flush=True)

    print(
        f"[Local Qwen Debate] 完成: total={len(samples)}, failed={fail_cnt}, "
        f"fallback={fallback_cnt}, full_salf={full_salf_cnt}",
        flush=True,
    )
    return samples


__all__ = [
    "run_salf_debate",
    "run_salf_debate_with_mode",
    "run_explicit_multi_role_debate",
    "run_local_qwen_debate",
    "run_openai_compatible_api_debate",
    "salf_is_human",
    "annotate_samples_with_salf",
    "annotate_samples_with_local_qwen",
    "clear_local_debate_qwen_cache",
    "pick_best_cuda_device",
]


if __name__ == "__main__":
    """
    命令行用法示例（离线写入 debate_record / 人机标签，供符号化或其它下游使用）：

         python -m utils.salf_debate \\
             --input data/dpo_data/community_1/dpo_dataset_0.jsonl \\
             --output data/dpo_data/community_1/dpo_dataset_0_salf.jsonl \\
             --llm_model gpt-4o-mini-2024-07-18 \\
             --max_samples 50

    输出字段包含 debate_record、salf_is_human、salf_label；不写 salf_weight。
    """
    import argparse
    import json

    if len(sys.argv) == 1:
        print("[SALF Debate][SelfTest] case#1 local debate", flush=True)
        rec1, win1, src1 = run_salf_debate_with_mode("I love this game lol", mode="local")
        print(json.dumps({"win": win1, "source": src1, "meta": rec1.get("debate_meta")}, ensure_ascii=False, indent=2))

        print("[SALF Debate][SelfTest] case#2 api debate fallback(local when no api key)", flush=True)
        rec2, win2, src2 = run_salf_debate_with_mode(
            "I love this game lol",
            mode="api",
            fallback_to_local=True,
            api_key=None,
        )
        print(json.dumps({"win": win2, "source": src2, "meta": rec2.get("debate_meta")}, ensure_ascii=False, indent=2))
    else:
        parser = argparse.ArgumentParser(
            description="使用 SALF 对样本做辩论式检测，离线写入 debate_record 与人机标签（不写 DPO 权重）。"
        )
        parser.add_argument("--input", type=str, required=True, help="输入 DPO 数据文件路径（JSON 列表格式）")
        parser.add_argument("--output", type=str, required=True, help="输出带 SALF 标签的数据文件路径")
        parser.add_argument("--llm_model", type=str, required=True, help="用于辩论式检测的 LLM 模型名称")
        parser.add_argument("--text_field", type=str, default="chosen", help="用于送入辩论式检测的字段名（默认 'chosen'）")
        parser.add_argument("--max_samples", type=int, default=None, help="最多处理的样本数量（用于测试，默认全部处理）")
        parser.add_argument("--mode", type=str, default="auto", help="auto/remote/local/hybrid/api")
        parser.add_argument("--strict_debate", action="store_true", help="启用严格辩论：必须走 remote SALF 多角色辩论")
        args = parser.parse_args()

        if not os.path.isfile(args.input):
            raise FileNotFoundError(f"找不到输入文件：{args.input}")

        print(f"[SALF Debate] 读取输入文件：{args.input}")
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("输入文件格式错误：期望是 JSON 列表（list of dict）。")

        # 根据 max_samples 截断
        samples = data if args.max_samples is None else data[: args.max_samples]
        print(f"[SALF Debate] 共读取 {len(data)} 条样本，计划处理 {len(samples)} 条。")

        annotate_samples_with_salf(
            samples,
            llm_model=args.llm_model,
            text_field=args.text_field,
            mode=args.mode,
            strict_debate=bool(args.strict_debate),
        )

        # 将处理过的子集与未处理的尾部合并（保持长度不变）
        if args.max_samples is not None and args.max_samples < len(data):
            processed = samples + data[args.max_samples :]
        else:
            processed = samples

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(processed, f, ensure_ascii=False, indent=2)

        print(f"[SALF Debate] 处理完成，输出到：{args.output}")

