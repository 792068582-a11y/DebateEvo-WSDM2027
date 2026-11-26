from typing import Any, Optional


def norm_uid_key(uid) -> str:
    """
    将 label / 子进程里的用户 id 统一为 str 键，避免 numpy.str_、int 与 str 混用导致
    replaced_tweet_dict 查找不到。
    """
    if uid is None:
        return ""
    if isinstance(uid, (bytes, bytearray)):
        return uid.decode("utf-8", errors="replace").strip()
    return str(uid).strip()


def twibot_numeric_uid_tail(norm: str) -> Optional[str]:
    """
    Twibot label.csv 常见 ``u<digits>``；序列化/JSON/API 侧可能只剩数字串。
    若可解析为「纯数字 Twitter id」，返回数字串；否则 None。
    """
    s = (norm or "").strip()
    if not s:
        return None
    if s.isdigit():
        return s
    if len(s) > 1 and s[0] in "uU" and s[1:].isdigit():
        return s[1:]
    return None


def canon_uid_in_label_index(u: Any, uid_index_local: dict) -> Optional[Any]:
    """
    将任意类型的 uid 对齐到 label uid_index 的「实际键」。
    """
    if u is None:
        return None
    try:
        import numpy as np

        if isinstance(u, np.generic):
            u = u.item()
    except Exception:
        pass
    if isinstance(u, dict):
        for key in ("id", "uid", "user_id", "author_id", "value"):
            if key in u:
                c = canon_uid_in_label_index(u.get(key), uid_index_local)
                if c is not None:
                    return c
    try:
        if u in uid_index_local:
            return u
    except TypeError:
        pass
    nu = norm_uid_key(u)
    nu_tail = twibot_numeric_uid_tail(nu)
    for k in uid_index_local:
        kn = norm_uid_key(k)
        if kn == nu:
            return k
        if nu_tail:
            kt = twibot_numeric_uid_tail(kn)
            if kt is not None and kt == nu_tail:
                return k
    try:
        v = int(str(u).strip())
        if v in uid_index_local:
            return v
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def resolve_pool_uids_for_dpo(pool_ids, uid_index_local: dict) -> list:
    """
    将主进程传入的 uid 对齐到 label.csv 构成的 uid_index 的键（canonical）。
    """
    if not pool_ids:
        return []
    out = []
    seen = set()
    for u in pool_ids:
        c = canon_uid_in_label_index(u, uid_index_local)
        if c is None or c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


def build_uid_alias_index(uid_index_local: dict) -> dict:
    """
    构建 uid 别名到 label 实际键的映射。
    """
    alias = {}
    for k in uid_index_local.keys():
        kn = norm_uid_key(k)
        if not kn:
            continue
        alias.setdefault(kn, k)
        tail = twibot_numeric_uid_tail(kn)
        if tail:
            alias.setdefault(tail, k)
            alias.setdefault("u" + tail, k)
            alias.setdefault("U" + tail, k)
    return alias


def lookup_debate_for_uid(debate_map: dict, uid) -> Any:
    """
    从归一化键 debate_map 中解析辩论记录（兼容 int/str 键）。
    """
    if not debate_map:
        return None
    uk = norm_uid_key(uid)
    if uk in debate_map:
        return debate_map[uk]
    s = str(uid).strip() if uid is not None else ""
    if s and s in debate_map:
        return debate_map[s]
    for k, v in debate_map.items():
        if norm_uid_key(k) == uk:
            return v
    return None
