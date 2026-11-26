"""
人类节点：检测器打分 → 辩论式二次筛选 → 得到「拟机器人」用户集合，供 DPO 采样使用。
不参与 DPO 样本权重赋值；权重由检测器 logits / margin 等在 train.build_DPO_data 中写入各条样本。
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .salf_debate import run_salf_debate_with_mode


def human_node_indices(
    labels: torch.Tensor,
) -> torch.Tensor:
    """label.pt 约定：0=human，1=bot。"""
    return (labels.view(-1) == 0).nonzero(as_tuple=True)[0]


def rank_humans_by_detector_p_human(
    model: torch.nn.Module,
    inputs_pack: List[Any],
    human_indices: torch.Tensor,
) -> List[int]:
    """
    对全图前向，返回人类节点索引按「人类类概率」升序（越像 bot 越靠前）。
    inputs_pack: [des, tweets, num_prop, cat_prop, edge_index, edge_type]
    """
    model.eval()
    des, tweets, num_prop, cat_prop, edge_index, edge_type = inputs_pack[:6]
    with torch.no_grad():
        logits = model(des, tweets, num_prop, cat_prop, edge_index, edge_type)
        p_human = F.softmax(logits, dim=1)[:, 0]
    hi = human_indices.to(p_human.device).long()
    scores = p_human[hi]
    order = scores.argsort()  # 升序：p_human 低优先送辩论
    ranked = [int(hi[j].item()) for j in order.cpu().tolist()]
    return ranked


def debate_filter_humans(
    candidate_uids: List[Any],
    uid_index: Dict[Any, int],
    text_for_uid: Callable[[Any], str],
    debate_cfg: Dict[str, Any],
    max_calls: int,
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    对一批人类用户（已由检测器排序）依次做辩论式判别；
    辩论判为「非人类 / 反方胜」的 uid 归入拟机器人列表。

    返回：(debate_robot_uids, debate_records_by_uid)
    debate_records_by_uid 的 key 为 str(uid)。
    """
    debate_robot_uids: List[Any] = []
    records: Dict[str, Any] = {}
    dc = debate_cfg or {}
    mode = str(dc.get("mode", "remote"))
    llm_model = dc.get("llm_model")
    remote_model = dc.get("remote_model")
    local_model = dc.get("local_model")
    fallback_to_local = bool(dc.get("fallback_to_local", False))
    strict_debate = bool(dc.get("strict_debate", True))
    device = dc.get("debate_device", "auto")
    if isinstance(device, str) and device.strip().lower() == "auto":
        device = None

    # 仅对 API 路径并发：remote/hybrid 会动态改写 sys.modules，不适合多线程。
    enable_async_api = bool(dc.get("async_api", True))
    api_concurrency = int(dc.get("api_concurrency", 8))
    api_concurrency = max(1, min(api_concurrency, 64))

    prepared: List[Tuple[Any, str]] = []
    for uid in candidate_uids:
        if len(prepared) >= max_calls:
            break
        if uid not in uid_index:
            continue
        text = (text_for_uid(uid) or "").strip()
        if len(text) < 8:
            continue
        prepared.append((uid, text[:4000]))

    def _run_one(uid: Any, text_in: str) -> Tuple[Any, Optional[Dict[str, Any]], Optional[str], Optional[str]]:
        try:
            debate_record, win, _src = run_salf_debate_with_mode(
                text_in,
                mode=mode,
                llm_model=llm_model,
                remote_model=remote_model,
                local_model=local_model or "Qwen/Qwen2.5-3B-Instruct",
                fallback_to_local=fallback_to_local,
                strict_debate=strict_debate,
                device=device,
                api_base_url=dc.get("api_base_url"),
                api_model=dc.get("api_model"),
                api_key=dc.get("api_key"),
                api_key_env=str(dc.get("api_key_env", "DEEPSEEK_API_KEY")),
                api_timeout_sec=float(dc.get("api_timeout_sec", 120)),
            )
            return uid, debate_record, win, None
        except Exception as e:
            return uid, None, None, str(e)

    is_api_mode = mode in {"api", "debate_api"}
    if enable_async_api and is_api_mode and api_concurrency > 1 and len(prepared) > 1:
        done_map: Dict[str, Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]] = {}
        with ThreadPoolExecutor(max_workers=min(api_concurrency, len(prepared))) as ex:
            futures = [ex.submit(_run_one, uid, text_in) for uid, text_in in prepared]
            for fut in as_completed(futures):
                uid, debate_record, win, err = fut.result()
                done_map[str(uid)] = (debate_record, win, err)
        for uid, _text_in in prepared:
            sk = str(uid)
            debate_record, win, err = done_map.get(sk, (None, None, "missing_result"))
            if err is not None:
                print(f"[human_gate] uid={uid} 辩论失败，跳过: {err}", flush=True)
                continue
            records[sk] = debate_record
            if win != "positive":
                debate_robot_uids.append(uid)
    else:
        for uid, text_in in prepared:
            uid, debate_record, win, err = _run_one(uid, text_in)
            if err is not None:
                print(f"[human_gate] uid={uid} 辩论失败，跳过: {err}", flush=True)
                continue
            sk = str(uid)
            records[sk] = debate_record
            if win != "positive":
                debate_robot_uids.append(uid)
    return debate_robot_uids, records


def save_human_gate_artifact(
    path: str,
    debate_robot_uids: List[Any],
    debate_records_by_uid: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "debate_robot_uids": [str(u) for u in debate_robot_uids],
        "debate_records_by_uid": debate_records_by_uid,
        "meta": meta or {},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
