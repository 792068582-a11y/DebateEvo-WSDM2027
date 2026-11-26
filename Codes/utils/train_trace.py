import json
import os
import statistics


def print_evobot_dpo_traces(
    dpo_rows: list,
    epoch: int,
    *,
    dpo_excluded_due_to_rewrite_fail: int,
    n_rewrite_ok: int,
    n_rewrite_fail: int,
    debate_source_counter: dict = None,
    debate_parse_failed_count: int = 0,
) -> None:
    n = len(dpo_rows) if dpo_rows else 0
    if n == 0:
        print(
            f"[EvoTrace][Epoch {epoch}] dpo_size=0 | rewrite_ok={n_rewrite_ok} fail={n_rewrite_fail} "
            f"dpo_excluded_due_to_rewrite_fail={dpo_excluded_due_to_rewrite_fail}",
            flush=True,
        )
        return
    chs, rjs, mgs = [], [], []
    n_pos = 0
    for r in dpo_rows:
        try:
            pc = float(r.get("dpo_chosen_p_human", r.get("botrgcn_p_human", 0.0)))
            pr = float(r.get("dpo_rejected_p_human", r.get("botrgcn_p_human_rejected", 0.0)))
        except (TypeError, ValueError):
            continue
        chs.append(pc)
        rjs.append(pr)
        mg = float(r.get("dpo_score_margin", pc - pr))
        mgs.append(mg)
        if pc > pr + 1e-9:
            n_pos += 1
    h_ch = sum(chs) / max(len(chs), 1)
    h_rj = sum(rjs) / max(len(rjs), 1)
    h_mg = sum(mgs) / max(len(mgs), 1)
    r_ratio = n_pos / max(n, 1)
    ds = {}
    for r in dpo_rows:
        s = r.get("human_gate_debate_source")
        if s is not None and str(s).strip():
            k = str(s)
            ds[k] = ds.get(k, 0) + 1
    n_parse_row = sum(1 for r in dpo_rows if bool(r.get("human_gate_parse_failed", False)))
    print(
        f"[EvoTrace][Epoch {epoch}] dpo_size={n} | "
        f"chosen_p_human_mean={h_ch:.4f} rejected_p_human_mean={h_rj:.4f} "
        f"score_margin_mean={h_mg:.4f} frac_chosen_gt_rejected={r_ratio:.2%} | "
        f"rewrite_ok={n_rewrite_ok} rewrite_failed={n_rewrite_fail} "
        f"dpo_excluded_due_to_rewrite_fail={dpo_excluded_due_to_rewrite_fail}",
        flush=True,
    )
    print(
        f"[EvoTrace][Epoch {epoch}] dpo row debate_source(attached)={ds} | "
        f"human_gate_parse_failed(rows)={n_parse_row} | "
        f"global_debate_parse_failed={debate_parse_failed_count}",
        flush=True,
    )
    if debate_source_counter:
        print(
            f"[EvoTrace][Epoch {epoch}] debate_source_all_candidates={dict(debate_source_counter)}",
            flush=True,
        )
    for i, r in enumerate(dpo_rows[:3]):
        pc = r.get("dpo_chosen_p_human", r.get("botrgcn_p_human", ""))
        pr = r.get("dpo_rejected_p_human", r.get("botrgcn_p_human_rejected", ""))
        m = r.get("dpo_score_margin", "")
        print(f"[DPO 样本 {i}] chosen_score={pc} rejected_score={pr} score_margin={m}", flush=True)


def export_symbolic_style_jsonl(comm: int, epoch: int, dpo_rows: list) -> int:
    path = os.path.join("./data/dpo_data", f"community_{comm}", f"symbolic_style_eval_epoch_{epoch}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in dpo_rows or []:
            for line in r.get("_symbolic_style_eval") or []:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                n += 1
    if n:
        print(f"[DPO+symbolic] 已写风格评估 jsonl: {path} 行数={n}", flush=True)
    return n


def print_symbolic_dpo_preference_stats(dpo_rows: list) -> None:
    sy = [r for r in (dpo_rows or []) if r.get("dpo_preference_score_mode") == "detector+lambda*symbolic"]
    if not sy:
        return
    sc_all = []
    for r in sy:
        sc_all.append(float(r.get("symbolic_score_chosen", 0.0)))
        sc_all.append(float(r.get("symbolic_score_rejected", 0.0)))
    mean_s = statistics.mean(sc_all) if sc_all else 0.0
    std_s = statistics.stdev(sc_all) if len(sc_all) > 1 else 0.0
    n_changed = sum(1 for r in sy if r.get("whether_symbolic_changed_ranking"))
    n_rw_ch = sum(1 for r in sy if r.get("whether_rewrite_entered_chosen"))
    n_pf = sum(
        1
        for r in sy
        if r.get("parse_failed_symbolic_chosen") or r.get("parse_failed_symbolic_rejected")
    )
    src = {}
    for r in sy:
        for k in ("symbolic_source_chosen", "symbolic_source_rejected"):
            a = r.get(k)
            if a is not None:
                src[str(a)] = src.get(str(a), 0) + 1
    print(
        f"[DPO+symbolic] 条数={len(sy)} symbolic_score mean={mean_s:.4f} std={std_s:.4f} "
        f"frac_symbolic_changed_ranking={n_changed / max(len(sy), 1):.2%} "
        f"symbolic_rewrite_as_chosen={n_rw_ch} parse_failed_in_pair={n_pf} source_counter~={src}",
        flush=True,
    )
