#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, SEQ_5, assignment_delta, concat_existing, eval_row,
    run_tracker, summarize_assignment_delta,
)


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_cost_refiner_crossseq_50f"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_default_old_impl", "kind": "conflict"},
    {"run": "conflict_cost_refiner_full", "kind": "cost_refiner"},
]


def exp_name(run, seq):
    return "conflict_cost_refiner_cross50_{}_{}".format(run, seq)


def _split_count(value):
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return len([part for part in text.split("|") if part != ""])


def _component_stats(debug_df):
    columns = [
        "seq", "run", "components", "modified_components", "modified_row_events",
        "mean_conflict_score", "mean_delta_norm", "too_large_components",
    ]
    if debug_df.empty:
        return pd.DataFrame(columns=columns)
    df = debug_df.copy()
    for col in ["modified", "conflict_score", "delta_norm"]:
        if col not in df.columns:
            df[col] = 0
    if "modified_rows" not in df.columns:
        df["modified_rows"] = ""
    if "skip_reason" not in df.columns:
        df["skip_reason"] = ""
    rows = []
    for (seq, run), group in df.groupby(["seq", "run"], dropna=False):
        rows.append({
            "seq": seq,
            "run": run,
            "components": int(len(group)),
            "modified_components": int(pd.to_numeric(group["modified"], errors="coerce").fillna(0).sum()),
            "modified_row_events": int(group["modified_rows"].map(_split_count).sum()),
            "mean_conflict_score": float(pd.to_numeric(group["conflict_score"], errors="coerce").fillna(0).mean()),
            "mean_delta_norm": float(pd.to_numeric(group["delta_norm"], errors="coerce").fillna(0).mean()),
            "too_large_components": int((group["skip_reason"].fillna("") == "subgraph_too_large").sum()),
        })
    return pd.DataFrame(rows, columns=columns)


def _expert_usage(debug_df):
    columns = ["seq", "run", "selected_expert", "count", "ratio"]
    if debug_df.empty or "selected_expert" not in debug_df.columns:
        return pd.DataFrame(columns=columns)
    rows = []
    for (seq, run), group in debug_df.groupby(["seq", "run"], dropna=False):
        counts = group["selected_expert"].value_counts()
        total = int(counts.sum())
        for expert, count in counts.items():
            rows.append({
                "seq": seq,
                "run": run,
                "selected_expert": expert,
                "count": int(count),
                "ratio": float(count) / float(max(total, 1)),
            })
    return pd.DataFrame(rows, columns=columns)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    delta_parts = []
    debug_paths = []

    for seq in SEQ_5:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_assignment_debug.csv"
        for cfg in RUNS:
            run = cfg["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_assignment_debug.csv".format(run)
            cost_debug = REPORT_ROOT / "logs" / seq / "{}_cost_debug.csv".format(run)
            if cfg["kind"] == "old":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug, force=True)
            elif cfg["kind"] == "conflict":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug, use_conflict=True, force=True)
            else:
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_cost_refiner=True,
                    cost_refiner_debug_file=cost_debug,
                    cost_expert_mode="full",
                    force=True,
                )
                debug_paths.append((run, cost_debug))
            metric_rows.append(eval_row(seq, run, exp))
            if cfg["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_crossseq_50f.csv", index=False)

    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    delta_summary = summarize_assignment_delta(deltas)
    delta_summary.to_csv(REPORT_ROOT / "assignment_gain_crossseq_50f.csv", index=False)

    debug_frames = []
    for run, path in debug_paths:
        df = concat_existing([path])
        if not df.empty:
            df["run"] = run
            debug_frames.append(df)
    debug_df = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    component_stats = _component_stats(debug_df)
    expert_usage = _expert_usage(debug_df)
    component_stats.to_csv(REPORT_ROOT / "component_stats_crossseq_50f.csv", index=False)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_crossseq_50f.csv", index=False)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    old_impl = metrics[metrics["run"] == "conflict_default_old_impl"].set_index("seq")
    new_impl = metrics[metrics["run"] == "conflict_cost_refiner_full"].set_index("seq")
    no_harm = bool(
        (new_impl["mota"] >= old["mota"] - 1e-12).all() and
        (new_impl["num_switches"] <= old["num_switches"] + 1e-12).all()
    )
    old_impl_delta = old_impl["mota"] - old["mota"]
    new_delta = new_impl["mota"] - old["mota"]
    trend_same_sign = bool(((old_impl_delta >= -1e-12) == (new_delta >= -1e-12)).all())
    positive_new = int((new_delta > 1e-12).sum())
    changed_summary = delta_summary[
        delta_summary["run"] == "conflict_cost_refiner_full"] if not delta_summary.empty else pd.DataFrame()
    changed_seqs = int((changed_summary["assignment_changed"] > 0).sum()) if not changed_summary.empty else 0

    lines = [
        "# Conflict-MoE Cost Refiner Cross-Seq 50f Report",
        "",
        "Scope: five sequences, first 50 frames. No ablation, no local reassignment.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        delta_summary.to_markdown(index=False),
        "",
        "## Expert Usage",
        "",
        expert_usage.to_markdown(index=False),
        "",
        "## Component Stats",
        "",
        component_stats.to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        "- New cost refiner no-harm vs old_rebuilt_default by MOTA/ID switches on all five: `{}`".format(no_harm),
        "- New cost refiner reproduces old cost-only MOTA trend signs: `{}`".format(trend_same_sign),
        "- Sequences with positive new MOTA delta vs old: `{}` / 5".format(positive_new),
        "- Sequences with final assignment changes vs old: `{}` / 5".format(changed_seqs),
    ]
    (REPORT_ROOT / "conflict_cost_refiner_crossseq_50f_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "conflict_cost_refiner_crossseq_50f_report.md"))


if __name__ == "__main__":
    main()
