#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, SEQ_5, assignment_delta, concat_existing, eval_row,
    run_tracker, summarize_assignment_delta,
)


REPORT_ROOT = PROJECT_ROOT / "reports/motion_source_moe_crossseq_50f"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_cost_refiner_full", "kind": "conflict_cost_refiner"},
    {"run": "motion_moe_full", "kind": "motion_moe", "mode": "full"},
]


def exp_name(run, seq):
    return "motion_source_moe_cross50_{}_{}".format(run, seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    delta_parts = []
    debug_paths = []

    for seq in SEQ_5:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_association_debug.csv"
        for cfg in RUNS:
            run = cfg["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_association_debug.csv".format(run)
            if cfg["kind"] == "old":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug, force=True)
            elif cfg["kind"] == "conflict_cost_refiner":
                cost_debug = REPORT_ROOT / "logs" / seq / "{}_cost_refiner_debug.csv".format(run)
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_cost_refiner=True,
                    cost_refiner_debug_file=cost_debug,
                    cost_expert_mode="full",
                    force=True,
                )
            else:
                moe_debug = REPORT_ROOT / "logs" / seq / "{}_motion_moe_debug.csv".format(run)
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_motion_moe=True,
                    motion_moe_mode=cfg["mode"],
                    motion_moe_debug_file=moe_debug,
                    force=True,
                )
                debug_paths.append((run, moe_debug))
            metrics_rows.append(eval_row(seq, run, exp))
            if cfg["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))

    metrics = pd.DataFrame(metrics_rows)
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
    debug = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    expert_usage = _expert_usage(debug)
    flow_quality = _flow_quality(debug)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_crossseq_50f.csv", index=False)
    flow_quality.to_csv(REPORT_ROOT / "flow_quality_crossseq_50f.csv", index=False)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    conflict = metrics[metrics["run"] == "conflict_cost_refiner_full"].set_index("seq")
    full = metrics[metrics["run"] == "motion_moe_full"].set_index("seq")
    full_delta = full["mota"] - old["mota"]
    conflict_delta = conflict["mota"] - old["mota"]
    no_harm = bool((full["mota"] >= old["mota"] - 1e-12).all() and
                   (full["num_switches"] <= old["num_switches"] + 1e-12).all())
    positive_count = int((full_delta > 1e-12).sum())
    idf1_positive_count = int(((full["idf1"] - old["idf1"]) > 1e-12).sum())
    better_than_conflict = bool(full["mota"].sum() > conflict["mota"].sum() + 1e-12)

    lines = [
        "# Motion-Source MoE Cross-Seq 50f Report",
        "",
        "Scope: five sequences, first 50 frames. No formal ablation.",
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
        "## Flow Quality",
        "",
        flow_quality.to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        "- `motion_moe_full` summed MOTA better than old_rebuilt_default: `{}`".format(
            bool(full["mota"].sum() > old["mota"].sum() + 1e-12)),
        "- `motion_moe_full` summed MOTA better than conflict_cost_refiner_full: `{}`".format(better_than_conflict),
        "- Positive MOTA sequences vs old: `{}` / 5".format(positive_count),
        "- Positive IDF1 sequences vs old: `{}` / 5".format(idf1_positive_count),
        "- No-harm by MOTA/ID switches on all five: `{}`".format(no_harm),
        "- Worth next-stage mainline: `{}`".format(bool(no_harm and positive_count > 1)),
    ]
    (REPORT_ROOT / "motion_source_moe_crossseq_50f_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "motion_source_moe_crossseq_50f_report.md"))


def _expert_usage(debug):
    columns = ["seq", "run", "selected_expert", "count", "ratio", "mean_alpha"]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (seq, run), group in debug.groupby(["seq", "run"], dropna=False):
        counts = group["selected_expert"].value_counts()
        total = int(counts.sum())
        for expert, count in counts.items():
            sub = group[group["selected_expert"] == expert]
            rows.append({
                "seq": seq,
                "run": run,
                "selected_expert": expert,
                "count": int(count),
                "ratio": float(count) / float(max(total, 1)),
                "mean_alpha": float(pd.to_numeric(sub["alpha"], errors="coerce").fillna(0).mean()),
            })
    return pd.DataFrame(rows, columns=columns)


def _flow_quality(debug):
    columns = ["seq", "run", "rows", "global_valid_ratio", "mean_global_conf",
               "mean_global_reproj", "local_valid_ratio", "mean_local_conf",
               "mean_residual_mag", "top1_changed_rows"]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    return debug.groupby(["seq", "run"]).agg(
        rows=("track_id", "size"),
        global_valid_ratio=("global_valid", "mean"),
        mean_global_conf=("global_confidence", "mean"),
        mean_global_reproj=("global_reproj_error", "mean"),
        local_valid_ratio=("residual_valid", "mean"),
        mean_local_conf=("local_confidence", "mean"),
        mean_residual_mag=("residual_magnitude", "mean"),
        top1_changed_rows=("top1_changed", "sum"),
    ).reset_index()


if __name__ == "__main__":
    main()
