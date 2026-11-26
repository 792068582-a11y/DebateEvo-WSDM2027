"""
BotRGCN 文本门控（符号化阶段）：最简实现为恒等映射，保证符号化管线可 import、可跑通。

若后续需要按检测器分数过滤符号化输出，可在此实现真实门控逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def apply_botrgcn_gate_to_symbolic_staged(
    staged: List[Dict[str, Any]],
    gate_comm: Optional[int],
    gate_epoch: Optional[int],
    sym_cfg: Dict[str, Any],
    symbolic_device: Optional[str],
) -> List[Dict[str, Any]]:
    """当前不做过滤，原样返回 staged。"""
    if not staged:
        return staged
    _ = (gate_comm, gate_epoch, sym_cfg, symbolic_device)
    return list(staged)


__all__ = ["apply_botrgcn_gate_to_symbolic_staged"]
