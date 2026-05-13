#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, assignment_delta, eval_row, run_tracker,
)


REPORT_ROOT = PROJECT_ROOT / "reports/stage_aware_conflict_moe_diagnosis"
SEQS = ["uav0000297_00000_v", "uav0000249_02688_v", "uav0000188_00000_v"]


def exp_name(run, seq):
    return "stage_aware_diag_{}_{}".format(run, seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    stage_parts = []
    missed_parts = []

    for seq in SEQS:
        log_dir = REPORT_ROOT / "logs" / seq
        old_debug = log_dir / "old_rebuilt_default_association_debug.csv"
        old_cost_debug = log_dir / "old_cost_only_impl_association_debug.csv"
        first_only_debug = log_dir / "conflict_cost_refiner_first_only_association_debug.csv"
        first_only_refiner_debug = log_dir / "conflict_cost_refiner_first_only_cost_refiner_debug.csv"

        run_tracker(seq, exp_name("old_rebuilt_default", seq), REPORT_ROOT,
                    association_debug_file=old_debug, force=True)
        run_tracker(seq, exp_name("old_cost_only_impl", seq), REPORT_ROOT,
                    association_debug_file=old_cost_debug, use_conflict=True, force=True)
        run_tracker(
            seq, exp_name("conflict_cost_refiner_first_only", seq), REPORT_ROOT,
            association_debug_file=first_only_debug,
            use_cost_refiner=True,
            cost_refiner_debug_file=first_only_refiner_debug,
            cost_expert_mode="full",
            force=True,
        )

        for run in ("old_rebuilt_default", "old_cost_only_impl", "conflict_cost_refiner_first_only"):
            metric_rows.append(eval_row(seq, run, exp_name(run, seq)))

        old_delta = assignment_delta(old_debug, old_cost_debug, seq, "old_cost_only_impl")
        first_delta = assignment_delta(old_debug, first_only_debug, seq, "conflict_cost_refiner_first_only")
        stage_parts.append(stage_summary(old_delta, "old_cost_only_impl"))
        stage_parts.append(stage_summary(first_delta, "conflict_cost_refiner_first_only"))
        missed_parts.append(missed_changes(old_delta, first_delta, seq))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_diagnosis.csv", index=False)
    stage_summary_df = pd.concat(stage_parts, ignore_index=True) if stage_parts else pd.DataFrame()
    stage_summary_df.to_csv(REPORT_ROOT / "stage_contribution_summary.csv", index=False)
    old_vs_first = build_old_vs_first(stage_summary_df)
    old_vs_first.to_csv(REPORT_ROOT / "old_vs_first_only_assignment_changes.csv", index=False)
    missed = pd.concat(missed_parts, ignore_index=True) if missed_parts else pd.DataFrame()
    missed.to_csv(REPORT_ROOT / "missed_gain_cases.csv", index=False)
    write_report(metrics, stage_summary_df, old_vs_first, missed)
    print("report={}".format(REPORT_ROOT / "stage_coverage_diagnosis_report.md"))


def stage_summary(delta, run):
    if delta.empty or "stage" not in delta.columns:
        return pd.DataFrame(columns=["seq", "run", "stage", "common_rows", "assignment_changed"])
    return delta.groupby(["seq", "stage"], dropna=False).agg(
        common_rows=("assignment_changed", "size"),
        assignment_changed=("assignment_changed", "sum"),
    ).reset_index().assign(run=run)[["seq", "run", "stage", "common_rows", "assignment_changed"]]


def build_old_vs_first(stage_summary_df):
    if stage_summary_df.empty:
        return pd.DataFrame()
    old = stage_summary_df[stage_summary_df["run"] == "old_cost_only_impl"].rename(
        columns={"assignment_changed": "old_cost_only_changes"})
    first = stage_summary_df[stage_summary_df["run"] == "conflict_cost_refiner_first_only"].rename(
        columns={"assignment_changed": "first_only_changes"})
    merged = pd.merge(
        old[["seq", "stage", "common_rows", "old_cost_only_changes"]],
        first[["seq", "stage", "first_only_changes"]],
        on=["seq", "stage"],
        how="outer",
    ).fillna(0)
    merged["missed_by_first_only"] = merged["old_cost_only_changes"] - merged["first_only_changes"]
    return merged.sort_values(["seq", "stage"]).reset_index(drop=True)


def missed_changes(old_delta, first_delta, seq):
    key = ["frame", "cls_id", "stage", "track_id"]
    cols = key + ["assignment_changed", "matched_old", "matched_run",
                  "assigned_det_index_old", "assigned_det_index_run"]
    if old_delta.empty or first_delta.empty:
        return pd.DataFrame(columns=["seq"] + cols)
    old = old_delta[cols].rename(columns={
        "assignment_changed": "old_cost_changed",
        "matched_run": "old_cost_matched",
        "assigned_det_index_run": "old_cost_det",
    })
    first = first_delta[key + ["assignment_changed"]].rename(columns={
        "assignment_changed": "first_only_changed",
    })
    merged = pd.merge(old, first, on=key, how="left").fillna({"first_only_changed": 0})
    missed = merged[(merged["old_cost_changed"] == 1) & (merged["first_only_changed"] == 0)].copy()
    missed["seq"] = seq
    return missed


def write_report(metrics, stage_summary_df, old_vs_first, missed):
    lines = [
        "# Stage-Aware Conflict-MoE Diagnosis",
        "",
        "Scope: three sequences, first 50 frames. This is diagnosis only; no 3x50 stage-aware run is implied by this report.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Stage Contribution Summary",
        "",
        stage_summary_df.to_markdown(index=False),
        "",
        "## Old Cost-Only vs First-Only Assignment Changes",
        "",
        old_vs_first.to_markdown(index=False),
        "",
        "## Missed Cases",
        "",
        "Rows where `old_cost_only_impl` changed assignment but `conflict_cost_refiner_first_only` did not: `{}`.".format(len(missed)),
        "",
    ]
    if not missed.empty:
        lines.extend([
            missed.groupby(["seq", "stage"], dropna=False).size().reset_index(name="missed_cases").to_markdown(index=False),
            "",
        ])

    def stage_total(run, stage):
        sub = stage_summary_df[(stage_summary_df["run"] == run) & (stage_summary_df["stage"] == stage)]
        return int(sub["assignment_changed"].sum()) if not sub.empty else 0

    second_old = stage_total("old_cost_only_impl", "second")
    unconfirmed_old = stage_total("old_cost_only_impl", "unconfirmed")
    lines.extend([
        "## Required Answers",
        "",
        "- Old cost-only changes by stage: first `{}`, second `{}`, unconfirmed `{}`.".format(
            stage_total("old_cost_only_impl", "first"), second_old, unconfirmed_old),
        "- First-only changes by stage: first `{}`, second `{}`, unconfirmed `{}`.".format(
            stage_total("conflict_cost_refiner_first_only", "first"),
            stage_total("conflict_cost_refiner_first_only", "second"),
            stage_total("conflict_cost_refiner_first_only", "unconfirmed")),
        "- Enable second candidate: `{}`.".format(second_old > 0),
        "- Enable unconfirmed candidate: `{}`.".format(unconfirmed_old > 0),
    ])
    (REPORT_ROOT / "stage_coverage_diagnosis_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
