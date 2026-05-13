#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    METRICS, PROJECT_ROOT, SEQ_5, assignment_delta, concat_existing, eval_row,
    run_tracker, safety_summary, summarize_assignment_delta,
)
from lib.tracking_utils.conflict_debug import ConflictDebugWriter


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_refiner_crossseq_50f"
B_ROOT = PROJECT_ROOT / "reports/conflict_refiner_2seq"

REFINER_CONFIGS = {
    "conflict_refiner_strict": {"safe_mode": "strict", "min_cost_gain": 0.001, "max_changes": 2},
    "conflict_refiner_normal": {"safe_mode": "normal", "min_cost_gain": 0.0005, "max_changes": 4},
    "conflict_refiner_loose": {"safe_mode": "loose", "min_cost_gain": 0.0, "max_changes": 8},
}


def exp_name(run, seq):
    return "conflict_refiner_cross50_{}_{}".format(run, seq)


def select_best_from_2seq():
    metrics_path = B_ROOT / "metrics_2seq.csv"
    delta_path = B_ROOT / "assignment_change_2seq.csv"
    if not metrics_path.exists() or not delta_path.exists():
        return None, "missing_stage_b"
    metrics = pd.read_csv(metrics_path)
    deltas = pd.read_csv(delta_path)
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    candidates = []
    for run, cfg in REFINER_CONFIGS.items():
        cur = metrics[metrics["run"] == run].set_index("seq")
        if len(cur) == 0:
            continue
        d = deltas[deltas["run"] == run]
        signal = int(d["assignment_changed"].sum()) > 0 if len(d) else False
        no_harm = bool(
            (cur["mota"] >= old["mota"] - 1e-12).all() and
            (cur["num_switches"] <= old["num_switches"] + 1e-12).all()
        )
        if signal and no_harm:
            candidates.append({
                "run": run,
                "avg_idf1": float(cur["idf1"].mean()),
                "avg_mota": float(cur["mota"].mean()),
            })
    if not candidates:
        return None, "stage_b_not_ready"
    best = sorted(candidates, key=lambda row: (row["avg_idf1"], row["avg_mota"]), reverse=True)[0]
    return best["run"], ""


def write_skip(reason):
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["seq", "run", "exp_name", "result_file"] + METRICS).to_csv(
        REPORT_ROOT / "metrics_crossseq_50f.csv", index=False)
    pd.DataFrame(columns=["seq", "run", "common_rows", "assignment_changed", "first_assignment_changed"]).to_csv(
        REPORT_ROOT / "assignment_gain_crossseq_50f.csv", index=False)
    pd.DataFrame(columns=ConflictDebugWriter.FIELDNAMES + ["run"]).to_csv(
        REPORT_ROOT / "subgraph_stats_crossseq_50f.csv", index=False)
    pd.DataFrame(columns=["seq", "run", "accepted", "reject_reason", "count"]).to_csv(
        REPORT_ROOT / "safety_summary_crossseq_50f.csv", index=False)
    (REPORT_ROOT / "conflict_refiner_crossseq_50f_report.md").write_text(
        "# Conflict Refiner Cross-Seq 50F Report\n\n"
        "Stage C skipped: `{}`. Per protocol, 5x50 runs require Stage B no-harm and assignment-level signal.\n".format(reason)
    )


def main():
    best_run, reason = select_best_from_2seq()
    if best_run is None:
        write_skip(reason)
        print("skipped={}".format(reason))
        return

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = REFINER_CONFIGS[best_run]
    runs = [
        {"run": "old_rebuilt_default", "kind": "old"},
        {"run": "conflict_default_cost_only", "kind": "conflict"},
        {"run": best_run, "kind": "refiner"},
    ]
    metric_rows = []
    delta_parts = []
    debug_frames = []
    for seq in SEQ_5:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_assignment_debug.csv"
        for item in runs:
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
                    safe_mode=cfg["safe_mode"],
                    min_cost_gain=cfg["min_cost_gain"],
                    max_changes=cfg["max_changes"],
                )
                df = concat_existing([ref_debug])
                if not df.empty:
                    df["run"] = run
                    debug_frames.append(df)
            metric_rows.append(eval_row(seq, run, exp))
            if item["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_crossseq_50f.csv", index=False)
    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    assignment = summarize_assignment_delta(deltas)
    assignment.to_csv(REPORT_ROOT / "assignment_gain_crossseq_50f.csv", index=False)
    subgraph = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    subgraph.to_csv(REPORT_ROOT / "subgraph_stats_crossseq_50f.csv", index=False)
    safety = safety_summary(subgraph)
    safety.to_csv(REPORT_ROOT / "safety_summary_crossseq_50f.csv", index=False)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    ref = metrics[metrics["run"] == best_run].set_index("seq")
    no_harm = bool((ref["mota"] >= old["mota"] - 1e-12).all() and
                   (ref["num_switches"] <= old["num_switches"] + 1e-12).all())
    positive_signal = bool(len(assignment[assignment["run"] == best_run]) and
                           int(assignment[assignment["run"] == best_run]["assignment_changed"].sum()) > 0)
    lines = [
        "# Conflict Refiner Cross-Seq 50F Report",
        "",
        "Selected Stage B setting: `{}`.".format(best_run),
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        assignment.to_markdown(index=False),
        "",
        "## Safety",
        "",
        safety.to_markdown(index=False),
        "",
        "## Decision",
        "",
        "- 5x50 no-harm vs old_rebuilt_default: `{}`".format(no_harm),
        "- 5x50 assignment-level signal: `{}`".format(positive_signal),
        "- Ready for ablation: `{}`".format(bool(no_harm and positive_signal)),
    ]
    (REPORT_ROOT / "conflict_refiner_crossseq_50f_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "conflict_refiner_crossseq_50f_report.md"))


if __name__ == "__main__":
    main()
