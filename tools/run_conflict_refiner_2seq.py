#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, SEQ_2, assignment_delta, concat_existing, eval_row,
    result_file, run_tracker, safety_summary, summarize_assignment_delta,
)


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_refiner_2seq"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_default_cost_only", "kind": "conflict"},
    {"run": "conflict_refiner_strict", "kind": "refiner", "safe_mode": "strict", "min_cost_gain": 0.001, "max_changes": 2},
    {"run": "conflict_refiner_normal", "kind": "refiner", "safe_mode": "normal", "min_cost_gain": 0.0005, "max_changes": 4},
    {"run": "conflict_refiner_loose", "kind": "refiner", "safe_mode": "loose", "min_cost_gain": 0.0, "max_changes": 8},
]


def exp_name(run, seq):
    return "conflict_refiner2_{}_{}".format(run, seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    delta_parts = []
    refiner_debug_paths = []

    for seq in SEQ_2:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_assignment_debug.csv"
        for cfg in RUNS:
            run = cfg["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_assignment_debug.csv".format(run)
            ref_debug = REPORT_ROOT / "logs" / seq / "{}_subgraph_debug.csv".format(run)
            if cfg["kind"] == "old":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug)
            elif cfg["kind"] == "conflict":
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
                refiner_debug_paths.append((run, ref_debug))
            metric_rows.append(eval_row(seq, run, exp))
            if cfg["kind"] != "old":
                delta = assignment_delta(old_debug, assoc_debug, seq, run)
                delta_parts.append(delta)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_2seq.csv", index=False)

    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    delta_summary = summarize_assignment_delta(deltas)
    delta_summary.to_csv(REPORT_ROOT / "assignment_change_2seq.csv", index=False)

    debug_frames = []
    for run, path in refiner_debug_paths:
        df = concat_existing([path])
        if not df.empty:
            df["run"] = run
            debug_frames.append(df)
    subgraph_debug = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    subgraph_debug.to_csv(REPORT_ROOT / "subgraph_debug_2seq.csv", index=False)
    safety_summary(subgraph_debug).to_csv(REPORT_ROOT / "safety_reject_summary.csv", index=False)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    conflict = metrics[metrics["run"] == "conflict_default_cost_only"].set_index("seq")
    refiner_runs = [cfg["run"] for cfg in RUNS if cfg["kind"] == "refiner"]
    ref_metrics = metrics[metrics["run"].isin(refiner_runs)]
    best = ref_metrics.sort_values(["idf1", "mota"], ascending=[False, False]).head(1)
    signal = bool(len(delta_summary[delta_summary["run"].isin(refiner_runs)]) and
                  int(delta_summary[delta_summary["run"].isin(refiner_runs)]["assignment_changed"].sum()) > 0)
    no_harm_rows = []
    for run in refiner_runs:
        cur = metrics[metrics["run"] == run].set_index("seq")
        no_harm = bool(
            (cur["mota"] >= old["mota"] - 1e-12).all() and
            (cur["num_switches"] <= old["num_switches"] + 1e-12).all()
        )
        no_harm_rows.append({"run": run, "no_harm_vs_old": no_harm})
    no_harm_df = pd.DataFrame(no_harm_rows)
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    lines = [
        "# Conflict Refiner 2-Seq Report",
        "",
        "Scope: good `{}` and bad `{}`, first 50 frames only.".format(good, bad),
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Change",
        "",
        delta_summary.to_markdown(index=False),
        "",
        "## Safety Summary",
        "",
        safety_summary(subgraph_debug).to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        "- Local reassignment changed final assignment: `{}`".format(signal),
        "- Best refiner run by IDF1/MOTA: `{}`".format(best.iloc[0]["run"] if len(best) else ""),
        "- Good sequence better than cost-only Conflict-MoE for best refiner: `{}`".format(
            bool(len(best) and best.iloc[0]["seq"] == good and
                 best.iloc[0]["idf1"] >= conflict.loc[good, "idf1"] - 1e-12)),
        "- Bad sequence no-harm vs old for each refiner:",
        "",
        no_harm_df.to_markdown(index=False),
    ]
    (REPORT_ROOT / "conflict_refiner_2seq_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "conflict_refiner_2seq_report.md"))


if __name__ == "__main__":
    main()
