#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, SEQ_2, assignment_delta, concat_existing, eval_row,
    run_tracker, summarize_assignment_delta,
)


REPORT_ROOT = PROJECT_ROOT / "reports/conflict_cost_refiner_2seq"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_default_old_impl", "kind": "conflict"},
    {"run": "conflict_cost_refiner_full", "kind": "cost_refiner"},
]


def exp_name(run, seq):
    return "conflict_cost_refiner2_{}_{}".format(run, seq)


def _split_count(value):
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return len([part for part in text.split("|") if part != ""])


def _component_summary(debug_df):
    columns = [
        "seq", "run", "components", "modified_components", "modified_row_events",
        "safe_keep_old", "global_motion", "local_residual",
        "global_motion_ratio", "local_residual_ratio",
    ]
    if debug_df.empty:
        return pd.DataFrame(columns=columns)
    df = debug_df.copy()
    if "modified" not in df.columns:
        df["modified"] = 0
    if "modified_rows" not in df.columns:
        df["modified_rows"] = ""
    rows = []
    for (seq, run), group in df.groupby(["seq", "run"], dropna=False):
        experts = group["selected_expert"].value_counts() if "selected_expert" in group.columns else {}
        components = int(len(group))
        global_count = int(experts.get("global_motion", 0))
        residual_count = int(experts.get("local_residual", 0))
        rows.append({
            "seq": seq,
            "run": run,
            "components": components,
            "modified_components": int(pd.to_numeric(group["modified"], errors="coerce").fillna(0).sum()),
            "modified_row_events": int(group["modified_rows"].map(_split_count).sum()),
            "safe_keep_old": int(experts.get("safe_keep_old", 0)),
            "global_motion": global_count,
            "local_residual": residual_count,
            "global_motion_ratio": float(global_count) / float(max(components, 1)),
            "local_residual_ratio": float(residual_count) / float(max(components, 1)),
        })
    return pd.DataFrame(rows, columns=columns)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    delta_parts = []
    debug_paths = []

    for seq in SEQ_2:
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
    metrics.to_csv(REPORT_ROOT / "metrics_2seq.csv", index=False)

    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    delta_summary = summarize_assignment_delta(deltas)
    delta_summary.to_csv(REPORT_ROOT / "assignment_gain_2seq.csv", index=False)

    debug_frames = []
    for run, path in debug_paths:
        df = concat_existing([path])
        if not df.empty:
            df["run"] = run
            debug_frames.append(df)
    debug_df = pd.concat(debug_frames, ignore_index=True) if debug_frames else pd.DataFrame()
    debug_df.to_csv(REPORT_ROOT / "cost_refiner_debug_2seq.csv", index=False)
    component_summary = _component_summary(debug_df)

    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    old_impl = metrics[metrics["run"] == "conflict_default_old_impl"].set_index("seq")
    new_impl = metrics[metrics["run"] == "conflict_cost_refiner_full"].set_index("seq")
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    good_no_worse = bool(new_impl.loc[good, "mota"] >= old.loc[good, "mota"] - 1e-12)
    bad_no_harm = bool(
        new_impl.loc[bad, "mota"] >= old.loc[bad, "mota"] - 1e-12 and
        new_impl.loc[bad, "num_switches"] <= old.loc[bad, "num_switches"] + 1e-12
    )
    old_impl_changed = int(delta_summary[
        delta_summary["run"] == "conflict_default_old_impl"]["assignment_changed"].sum()) if not delta_summary.empty else 0
    new_changed = int(delta_summary[
        delta_summary["run"] == "conflict_cost_refiner_full"]["assignment_changed"].sum()) if not delta_summary.empty else 0
    trend_reproduced = bool(new_changed > 0 and new_impl["mota"].sum() >= old["mota"].sum() - 1e-12)

    lines = [
        "# Conflict-MoE Cost Refiner 2-Seq Report",
        "",
        "Scope: good `{}` and bad `{}`, first 50 frames only.".format(good, bad),
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        delta_summary.to_markdown(index=False),
        "",
        "## Component / Expert Usage",
        "",
        component_summary.to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        "- New cost refiner changed final assignments: `{}` (`{}` rows vs old).".format(new_changed > 0, new_changed),
        "- Old cost-only implementation changed final assignments: `{}` (`{}` rows vs old).".format(old_impl_changed > 0, old_impl_changed),
        "- Good sequence no worse than old_rebuilt_default by MOTA: `{}`".format(good_no_worse),
        "- Bad sequence no-harm vs old_rebuilt_default by MOTA/ID switches: `{}`".format(bad_no_harm),
        "- New cost refiner reproduces old cost-only trend enough for 5x50 probe: `{}`".format(trend_reproduced),
        "- Good sequence new-vs-old_impl MOTA delta: `{:.6f}`".format(
            float(new_impl.loc[good, "mota"] - old_impl.loc[good, "mota"])),
        "- Bad sequence new-vs-old_impl MOTA delta: `{:.6f}`".format(
            float(new_impl.loc[bad, "mota"] - old_impl.loc[bad, "mota"])),
    ]
    (REPORT_ROOT / "conflict_cost_refiner_2seq_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "conflict_cost_refiner_2seq_report.md"))


if __name__ == "__main__":
    main()
