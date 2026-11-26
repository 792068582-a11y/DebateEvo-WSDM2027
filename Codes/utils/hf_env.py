"""
模型权重只从 Hugging Face 官方 Hub 拉取：https://huggingface.co

若环境里已经把 ``HF_ENDPOINT`` 指到镜像站，这里会改回官方地址。
本地目录（``models/pretrained``、``ROBERTA_MODEL_PATH`` 等）仍优先于下载。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional
from urllib.parse import urlparse

OFFICIAL_HF_ENDPOINT = "https://huggingface.co"

# 这些主机不作为 Hub 端点。命中后改回官方站，不向它们发请求。
_NON_OFFICIAL_HOSTS = (
    "hf-mirror.com",
    "modelscope.cn",
    "www.modelscope.cn",
)


HF_HUB_REPO_ID_ALIASES: Dict[str, str] = {
    "Qwen/Qwen2-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
}
_ALIAS_LOGGED: set[str] = set()


def resolve_hf_hub_repo_id(repo_id: Optional[str]) -> Optional[str]:
    """本地路径原样返回；已知的旧 Hub id 映射到仍公开的仓库。"""
    if repo_id is None or not isinstance(repo_id, str):
        return repo_id
    s = repo_id.strip()
    if not s or s.startswith((".", "/", "~")) or "\\" in s:
        return repo_id
    mapped = HF_HUB_REPO_ID_ALIASES.get(s)
    if mapped and mapped != s:
        if s not in _ALIAS_LOGGED:
            _ALIAS_LOGGED.add(s)
            print(f"[hf_env] Hub repo id: {s!r} -> {mapped!r}", flush=True)
        return mapped
    return repo_id


def _is_non_official_endpoint(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(host == item or host.endswith("." + item) for item in _NON_OFFICIAL_HOSTS)


def _patch_huggingface_hub_runtime_endpoint(base: str) -> None:
    """huggingface_hub 在首次导入时固化 ENDPOINT；这里把它对齐到官方站。"""
    if not base:
        return
    b = base.rstrip("/")
    tpl = b + "/{repo_id}/resolve/{revision}/{filename}"
    try:
        import huggingface_hub.constants as _c

        _c.ENDPOINT = b
        _c.HUGGINGFACE_CO_URL_TEMPLATE = tpl
        _c.HUGGINGFACE_CO_URL_HOME = b + "/"
    except Exception:
        return
    mod = sys.modules.get("huggingface_hub.file_download")
    if mod is not None and hasattr(mod, "HUGGINGFACE_CO_URL_TEMPLATE"):
        mod.HUGGINGFACE_CO_URL_TEMPLATE = tpl


def apply_hf_hub_endpoint() -> str:
    """固定使用 https://huggingface.co，并忽略已设置的镜像端点。"""
    current = os.environ.get("HF_ENDPOINT", "").strip()
    if current and _is_non_official_endpoint(current):
        print("[hf_env] 忽略非官方 Hub 端点，改用 https://huggingface.co", flush=True)
    os.environ["HF_ENDPOINT"] = OFFICIAL_HF_ENDPOINT
    os.environ["HUGGINGFACE_ENDPOINT"] = OFFICIAL_HF_ENDPOINT
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "300")
    _patch_huggingface_hub_runtime_endpoint(OFFICIAL_HF_ENDPOINT)
    return OFFICIAL_HF_ENDPOINT
