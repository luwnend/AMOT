#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, assignment_delta, concat_existing, eval_row, run_tracker,
    summarize_assignment_delta,
)


REPORT_ROOT = PROJECT_ROOT / "reports/stage_aware_conflict_moe_3seq"
SEQS = ["uav0000249_02688_v", "uav0000297_00000_v", "uav0000188_00000_v"]

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_cost_refiner_first_only", "kind": "first_only"},
    {
        "run": "stage_aware_first_second",
        "kind": "stage_aware",
        "enable_second": True,
        "enable_unconfirmed": False,
    },
    {
        "run": "stage_aware_first_second_unconfirmed",
        "kind": "stage_aware",
        "enable_second": True,
        "enable_unconfirmed": True,
    },
    {"run": "old_cost_only_impl", "kind": "old_cost_only"},
]

STAGE_AWARE_FLAGS = [
    "--stage-aware-use-flow-cue",
    "--stage-aware-first-alpha", "0.85",
    "--stage-aware-first-max-delta", "0.25",
    "--stage-aware-first-min-conflict", "0.0",
    "--stage-aware-second-alpha", "0.10",
    "--stage-aware-second-max-delta", "0.05",
    "--stage-aware-second-min-conflict", "0.35",
    "--stage-aware-unconfirmed-alpha", "0.05",
    "--stage-aware-unconfirmed-max-delta", "0.03",
    "--stage-aware-unconfirmed-min-conflict", "0.55",
]


def exp_name(run, seq):
    return "stage_aware_3seq_{}_{}".format(run, seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    delta_parts = []
    debug_paths = []

    for seq in SEQS:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_association_debug.csv"
        for cfg in RUNS:
            run = cfg["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_association_debug.csv".format(run)
            if cfg["kind"] == "old":
                run_tracker(seq, exp, REPORT_ROOT, association_debug_file=assoc_debug, force=True)
            elif cfg["kind"] == "first_only":
                cost_debug = REPORT_ROOT / "logs" / seq / "{}_cost_refiner_debug.csv".format(run)
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_cost_refiner=True,
                    cost_refiner_debug_file=cost_debug,
                    cost_expert_mode="full",
                    force=True,
                )
            elif cfg["kind"] == "old_cost_only":
                run_tracker(seq, exp, REPORT_ROOT,
                            association_debug_file=assoc_debug,
                            use_conflict=True, force=True)
            else:
                stage_debug = REPORT_ROOT / "logs" / seq / "{}_stage_aware_debug.csv".format(run)
                flags = list(STAGE_AWARE_FLAGS)
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_stage_aware=True,
                    stage_aware_debug_file=stage_debug,
                    stage_aware_enable_second=bool(cfg.get("enable_second", False)),
                    stage_aware_enable_unconfirmed=bool(cfg.get("enable_unconfirmed", False)),
                    stage_aware_use_flow_cue=True,
                    extra_flags=flags,
                    force=True,
                )
                debug_paths.append((run, stage_debug))
            metrics_rows.append(eval_row(seq, run, exp))
            if cfg["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_3seq.csv", index=False)
    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    delta_summary = summarize_assignment_delta(deltas)
    delta_summary.to_csv(REPORT_ROOT / "assignment_gain_3seq.csv", index=False)
    debug = concat_debug(debug_paths)
    expert_usage = expert_usage_summary(debug)
    stage_usage = stage_usage_summary(debug)
    safety = safety_summary(metrics)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_3seq.csv", index=False)
    stage_usage.to_csv(REPORT_ROOT / "stage_usage_3seq.csv", index=False)
    safety.to_csv(REPORT_ROOT / "safety_summary_3seq.csv", index=False)
    write_report(metrics, delta_summary, expert_usage, stage_usage, safety)
    print("report={}".format(REPORT_ROOT / "stage_aware_conflict_moe_3seq_report.md"))


def concat_debug(debug_paths):
    frames = []
    for run, path in debug_paths:
        df = concat_existing([path])
        if not df.empty:
            df["run"] = run
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def expert_usage_summary(debug):
    columns = ["seq", "run", "stage", "selected_expert", "components", "modified_components", "delta_norm_sum"]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    df = debug.copy()
    df["modified"] = pd.to_numeric(df.get("modified", 0), errors="coerce").fillna(0)
    df["delta_norm"] = pd.to_numeric(df.get("delta_norm", 0), errors="coerce").fillna(0)
    return df.groupby(["seq", "run", "stage", "selected_expert"], dropna=False).agg(
        components=("component_id", "size"),
        modified_components=("modified", "sum"),
        delta_norm_sum=("delta_norm", "sum"),
    ).reset_index()[columns]


def stage_usage_summary(debug):
    columns = ["seq", "run", "stage", "components", "modified_components", "modified_rows", "delta_norm_sum"]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    df = debug.copy()
    df["modified"] = pd.to_numeric(df.get("modified", 0), errors="coerce").fillna(0)
    df["delta_norm"] = pd.to_numeric(df.get("delta_norm", 0), errors="coerce").fillna(0)
    df["modified_row_count"] = df.get("modified_rows", "").fillna("").map(
        lambda text: 0 if str(text).strip() == "" else len(str(text).split("|")))
    return df.groupby(["seq", "run", "stage"], dropna=False).agg(
        components=("component_id", "size"),
        modified_components=("modified", "sum"),
        modified_rows=("modified_row_count", "sum"),
        delta_norm_sum=("delta_norm", "sum"),
    ).reset_index()[columns]


def safety_summary(metrics):
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    rows = []
    for _, row in metrics.iterrows():
        if row["run"] == "old_rebuilt_default":
            continue
        seq = row["seq"]
        base = old.loc[seq]
        rows.append({
            "seq": seq,
            "run": row["run"],
            "mota_delta": float(row["mota"] - base["mota"]),
            "idf1_delta": float(row["idf1"] - base["idf1"]),
            "fp_delta": float(row["num_false_positives"] - base["num_false_positives"]),
            "ids_delta": float(row["num_switches"] - base["num_switches"]),
            "no_harm": int(
                row["mota"] >= base["mota"] - 1e-12 and
                row["num_false_positives"] <= base["num_false_positives"] + 1e-12 and
                row["num_switches"] <= base["num_switches"] + 1e-12
            ),
        })
    return pd.DataFrame(rows)


def write_report(metrics, delta_summary, expert_usage, stage_usage, safety):
    good = "uav0000249_02688_v"
    key = "uav0000297_00000_v"
    bad = "uav0000188_00000_v"
    viability = stage_aware_viability(metrics, delta_summary, safety, good, key, bad)
    passing = viability[viability["passes_3seq_gate"] == 1]["run"].tolist()
    best = "" if not passing else ", ".join(sorted(passing))
    lines = [
        "# Stage-Aware Conflict-MoE 3-Seq Report",
        "",
        "Scope: `{}`, `{}`, `{}`; first 50 frames.".format(good, key, bad),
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
        "## Stage Usage",
        "",
        stage_usage.to_markdown(index=False),
        "",
        "## Safety Summary",
        "",
        safety.to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        viability.to_markdown(index=False),
        "",
        "- Stage-aware candidates passing the full 3-seq gate: `{}`.".format(best),
        "- Proceed to 5x50: `{}`.".format(bool(best)),
    ]
    (REPORT_ROOT / "stage_aware_conflict_moe_3seq_report.md").write_text("\n".join(lines) + "\n")


def stage_aware_viability(metrics, delta_summary, safety, good, key, bad):
    """Apply the stricter progression gate from the experiment protocol."""
    rows = []
    stage_runs = sorted(safety[safety["run"].str.startswith("stage_aware")]["run"].unique())
    metric_idx = metrics.set_index(["seq", "run"])
    delta_idx = delta_summary.set_index(["seq", "run"]) if not delta_summary.empty else None

    def metric(seq, run, name, default=0.0):
        try:
            return float(metric_idx.loc[(seq, run), name])
        except KeyError:
            return default

    def assignment_changed(seq, run):
        if delta_idx is None:
            return 0
        try:
            return int(delta_idx.loc[(seq, run), "assignment_changed"])
        except KeyError:
            return 0

    for run in stage_runs:
        run_safety = safety[safety["run"] == run]
        no_harm_all = int(set(run_safety["seq"]) == set(SEQS) and (run_safety["no_harm"] == 1).all())
        good_not_below_first = int(
            metric(good, run, "mota") >= metric(good, "conflict_cost_refiner_first_only", "mota") - 1e-12 and
            metric(good, run, "num_false_positives") <= metric(good, "conflict_cost_refiner_first_only", "num_false_positives") + 1e-12
        )
        key_recovers_old_cost_only = int(
            metric(key, run, "mota") >= metric(key, "old_cost_only_impl", "mota") - 1e-12 and
            metric(key, run, "num_false_positives") <= metric(key, "old_cost_only_impl", "num_false_positives") + 1e-12
        )
        key_assignment_signal = int(assignment_changed(key, run) > 0)
        bad_no_harm = int(
            ((run_safety["seq"] == bad) & (run_safety["no_harm"] == 1)).any()
        )
        passes = int(
            no_harm_all and
            good_not_below_first and
            key_recovers_old_cost_only and
            key_assignment_signal and
            bad_no_harm
        )
        rows.append({
            "run": run,
            "no_harm_all_3seq": no_harm_all,
            "good_not_below_first_only": good_not_below_first,
            "key_recovers_old_cost_only": key_recovers_old_cost_only,
            "key_assignment_signal": key_assignment_signal,
            "bad_no_harm": bad_no_harm,
            "passes_3seq_gate": passes,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
