#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    METRICS, PROJECT_ROOT, SEQ_5, assignment_delta, concat_existing, eval_row,
    run_tracker, safety_summary, summarize_assignment_delta,
)
from lib.tracking_utils.conflict_debug import ConflictDebugWriter


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_refiner_ablation_50f"
C_ROOT = PROJECT_ROOT / "reports/conflict_refiner_crossseq_50f"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_default_cost_only", "kind": "conflict"},
    {"run": "local_reassignment_only_no_delta", "kind": "refiner", "ablation": "no_delta", "safe_mode": "normal"},
    {"run": "global_expert_only", "kind": "refiner", "ablation": "global_only", "safe_mode": "normal"},
    {"run": "residual_expert_only", "kind": "refiner", "ablation": "residual_only", "safe_mode": "normal"},
    {"run": "no_safe_verifier", "kind": "refiner", "ablation": "full", "safe_mode": "loose", "disable_safety": True},
    {"run": "full_conflict_refiner", "kind": "refiner", "ablation": "full", "safe_mode": "normal"},
]


def exp_name(run, seq):
    return "conflict_refiner_ablate50_{}_{}".format(run, seq)


def crossseq_ready():
    metrics_path = C_ROOT / "metrics_crossseq_50f.csv"
    assignment_path = C_ROOT / "assignment_gain_crossseq_50f.csv"
    if not metrics_path.exists() or not assignment_path.exists():
        return False
    metrics = pd.read_csv(metrics_path)
    assignment = pd.read_csv(assignment_path)
    if metrics.empty or assignment.empty:
        return False
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    ref_runs = [run for run in metrics["run"].unique() if run.startswith("conflict_refiner_")]
    for run in ref_runs:
        cur = metrics[metrics["run"] == run].set_index("seq")
        if len(cur) and (cur["mota"] >= old["mota"] - 1e-12).all():
            if int(assignment[assignment["run"] == run]["assignment_changed"].sum()) > 0:
                return True
    return False


def write_skip():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["seq", "run", "exp_name", "result_file"] + METRICS).to_csv(
        REPORT_ROOT / "metrics_ablation_50f.csv", index=False)
    pd.DataFrame(columns=["seq", "run", "common_rows", "assignment_changed", "first_assignment_changed"]).to_csv(
        REPORT_ROOT / "ablation_assignment_gain.csv", index=False)
    pd.DataFrame(columns=ConflictDebugWriter.FIELDNAMES + ["run"]).to_csv(
        REPORT_ROOT / "ablation_subgraph_stats.csv", index=False)
    (REPORT_ROOT / "ablation_report.md").write_text(
        "# Conflict Refiner Ablation 50F Report\n\n"
        "Stage D skipped: Stage C did not establish both no-harm and assignment-level signal.\n"
    )


def main():
    if not crossseq_ready():
        write_skip()
        print("skipped=stage_c_not_ready")
        return

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    delta_parts = []
    debug_frames = []
    for seq in SEQ_5:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_assignment_debug.csv"
        for item in RUNS:
            run = item["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_assignment_debug.csv".format(run)
            ref_debug = REPORT_ROOT / "logs" / seq / "{}_subgraph_debug.csv".format(run)
            if item["kind"] == "old":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug)
            elif item["kind"] == "conflict":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug, use_conflict=True)
            else:
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    refiner_debug_file=ref_debug,
                    use_refiner=True,
                    safe_mode=item.get("safe_mode", "normal"),
                    ablation=item.get("ablation", "full"),
                    min_cost_gain=0.0 if item.get("disable_safety", False) else 0.0005,
                    max_changes=12 if item.get("disable_safety", False) else 4,
                    disable_safety=item.get("disable_safety", False),
                )
                df = concat_existing([ref_debug])
                if not df.empty:
                    df["run"] = run
                    debug_frames.append(df)
            metric_rows.append(eval_row(seq, run, exp))
            if item["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_ablation_50f.csv", index=False)
    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    assignment = summarize_assignment_delta(deltas)
    assignment.to_csv(REPORT_ROOT / "ablation_assignment_gain.csv", index=False)
    subgraph = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    subgraph.to_csv(REPORT_ROOT / "ablation_subgraph_stats.csv", index=False)
    safety = safety_summary(subgraph)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    lines = [
        "# Conflict Refiner Ablation 50F Report",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        assignment.to_markdown(index=False),
        "",
        "## Safety Summary",
        "",
        safety.to_markdown(index=False),
        "",
        "## Required Answers",
        "",
    ]
    for run in [item["run"] for item in RUNS if item["kind"] != "old"]:
        cur = metrics[metrics["run"] == run].set_index("seq")
        if len(cur):
            lines.append("- `{}`: avg dMOTA vs old = {:.6f}, avg dIDF1 vs old = {:.6f}".format(
                run,
                float((cur["mota"] - old["mota"]).mean()),
                float((cur["idf1"] - old["idf1"]).mean()),
            ))
    (REPORT_ROOT / "ablation_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "ablation_report.md"))


if __name__ == "__main__":
    main()
