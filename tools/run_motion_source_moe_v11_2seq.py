#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, SEQ_2, assignment_delta, concat_existing, eval_row,
    run_tracker, summarize_assignment_delta,
)
from run_motion_source_moe_v11_diagnosis import build_attribution, summarize_errors


REPORT_ROOT = PROJECT_ROOT / "reports/motion_source_moe_v11_2seq"

RUNS = [
    {"run": "old_rebuilt_default", "kind": "old"},
    {"run": "conflict_cost_refiner_full", "kind": "conflict_cost_refiner"},
    {"run": "motion_moe_current", "kind": "motion_moe", "mode": "full", "flags": []},
    {
        "run": "motion_moe_low_alpha_very_conservative",
        "kind": "motion_moe",
        "mode": "full",
        "flags": [
            "--motion-moe-base-alpha", "0.05",
            "--motion-moe-alpha-max", "0.15",
            "--motion-moe-delta-max", "0.05",
            "--motion-moe-camera-alpha-max", "0.15",
            "--motion-moe-local-alpha-max", "0.15",
            "--motion-moe-v11-debug",
        ],
    },
    {
        "run": "motion_moe_low_alpha_conservative",
        "kind": "motion_moe",
        "mode": "full",
        "flags": [
            "--motion-moe-base-alpha", "0.10",
            "--motion-moe-alpha-max", "0.25",
            "--motion-moe-delta-max", "0.08",
            "--motion-moe-camera-alpha-max", "0.15",
            "--motion-moe-local-alpha-max", "0.25",
            "--motion-moe-v11-debug",
        ],
    },
    {
        "run": "motion_moe_agreement_gate_conservative",
        "kind": "motion_moe",
        "mode": "full",
        "flags": [
            "--motion-moe-base-alpha", "0.10",
            "--motion-moe-alpha-max", "0.25",
            "--motion-moe-delta-max", "0.08",
            "--motion-moe-camera-alpha-max", "0.15",
            "--motion-moe-local-alpha-max", "0.25",
            "--motion-moe-enable-agreement-gate",
            "--motion-moe-v11-debug",
        ],
    },
    {
        "run": "motion_moe_agreement_gate_very_conservative",
        "kind": "motion_moe",
        "mode": "full",
        "flags": [
            "--motion-moe-base-alpha", "0.05",
            "--motion-moe-alpha-max", "0.15",
            "--motion-moe-delta-max", "0.05",
            "--motion-moe-camera-alpha-max", "0.15",
            "--motion-moe-local-alpha-max", "0.15",
            "--motion-moe-enable-agreement-gate",
            "--motion-moe-v11-debug",
        ],
    },
]


def exp_name(run, seq):
    return "motion_source_moe_v11_{}_{}".format(run, seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    delta_parts = []
    debug_paths = []
    attribution_parts = []

    for seq in SEQ_2:
        old_debug = REPORT_ROOT / "logs" / seq / "old_rebuilt_default_association_debug.csv"
        for cfg in RUNS:
            run = cfg["run"]
            exp = exp_name(run, seq)
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_association_debug.csv".format(run)
            moe_debug = REPORT_ROOT / "logs" / seq / "{}_motion_moe_debug.csv".format(run)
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
                flags = list(cfg.get("flags", []))
                if "--motion-moe-v11-debug" not in flags:
                    flags.append("--motion-moe-v11-debug")
                run_tracker(
                    seq, exp, REPORT_ROOT,
                    association_debug_file=assoc_debug,
                    use_motion_moe=True,
                    motion_moe_mode=cfg["mode"],
                    motion_moe_debug_file=moe_debug,
                    extra_flags=flags,
                    force=True,
                )
                debug_paths.append((run, moe_debug))
            metrics_rows.append(eval_row(seq, run, exp))
            if cfg["kind"] != "old":
                delta_parts.append(assignment_delta(old_debug, assoc_debug, seq, run))
                if cfg["kind"] == "motion_moe":
                    attr = build_attribution(old_debug, assoc_debug, moe_debug, seq)
                    if not attr.empty:
                        attr["run"] = run
                        attribution_parts.append(attr)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(REPORT_ROOT / "metrics_v11_2seq.csv", index=False)
    deltas = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()
    delta_summary = summarize_assignment_delta(deltas)
    delta_summary.to_csv(REPORT_ROOT / "assignment_gain_v11_2seq.csv", index=False)

    debug = concat_debug(debug_paths)
    expert_usage = expert_usage_summary(debug)
    gate_debug = gate_debug_summary(debug)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_v11_2seq.csv", index=False)
    gate_debug.to_csv(REPORT_ROOT / "agreement_gate_debug.csv", index=False)

    attribution = pd.concat(attribution_parts, ignore_index=True) if attribution_parts else pd.DataFrame()
    negative_summary = negative_change_summary(attribution)
    negative_summary.to_csv(REPORT_ROOT / "negative_change_summary.csv", index=False)
    write_report(metrics, delta_summary, expert_usage, gate_debug, negative_summary)
    print("report={}".format(REPORT_ROOT / "motion_source_moe_v11_2seq_report.md"))


def concat_debug(debug_paths):
    frames = []
    for run, path in debug_paths:
        df = concat_existing([path])
        if not df.empty:
            df["run"] = run
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def expert_usage_summary(debug):
    columns = [
        "seq", "run", "selected_expert", "count", "ratio", "modified_rows",
        "mean_alpha", "mean_raw_alpha", "gate_pass_rows", "mean_gate",
    ]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (seq, run), group in debug.groupby(["seq", "run"], dropna=False):
        total = len(group)
        for expert, sub in group.groupby("selected_expert", dropna=False):
            alpha = pd.to_numeric(sub.get("alpha", 0), errors="coerce").fillna(0)
            raw_alpha = pd.to_numeric(sub.get("raw_alpha", alpha), errors="coerce").fillna(0)
            gate = pd.to_numeric(sub.get("agreement_gate", 0), errors="coerce").fillna(0)
            rows.append({
                "seq": seq,
                "run": run,
                "selected_expert": expert,
                "count": int(len(sub)),
                "ratio": float(len(sub)) / float(max(total, 1)),
                "modified_rows": int((alpha > 1e-12).sum()),
                "mean_alpha": float(alpha.mean()),
                "mean_raw_alpha": float(raw_alpha.mean()),
                "gate_pass_rows": int((gate > 0).sum()),
                "mean_gate": float(gate.mean()),
            })
    return pd.DataFrame(rows, columns=columns)


def gate_debug_summary(debug):
    columns = ["seq", "run", "selected_expert", "agreement_gate_reason", "count", "mean_alpha"]
    if debug.empty:
        return pd.DataFrame(columns=columns)
    df = debug.copy()
    for col in ["agreement_gate_reason", "selected_expert"]:
        if col not in df.columns:
            df[col] = ""
    df["alpha"] = pd.to_numeric(df.get("alpha", 0), errors="coerce").fillna(0)
    return df.groupby(["seq", "run", "selected_expert", "agreement_gate_reason"], dropna=False).agg(
        count=("track_id", "size"),
        mean_alpha=("alpha", "mean"),
    ).reset_index()[columns]


def negative_change_summary(attribution):
    columns = [
        "seq", "run", "selected_expert", "assignment_effect", "count",
        "mean_alpha", "mean_det_score", "mean_track_area",
    ]
    if attribution.empty:
        return pd.DataFrame(columns=columns)
    df = attribution.copy()
    for col in ["selected_expert", "assignment_effect"]:
        if col not in df.columns:
            df[col] = ""
    df["alpha"] = pd.to_numeric(df.get("alpha", 0), errors="coerce").fillna(0)
    df["detection_score"] = pd.to_numeric(df.get("detection_score", 0), errors="coerce").fillna(0)
    df["track_area"] = pd.to_numeric(df.get("track_area", 0), errors="coerce").fillna(0)
    return df.groupby(["seq", "run", "selected_expert", "assignment_effect"], dropna=False).agg(
        count=("track_id", "size"),
        mean_alpha=("alpha", "mean"),
        mean_det_score=("detection_score", "mean"),
        mean_track_area=("track_area", "mean"),
    ).reset_index()[columns]


def write_report(metrics, delta_summary, expert_usage, gate_debug, negative_summary):
    good = "uav0000249_02688_v"
    bad = "uav0000188_00000_v"
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    current = metrics[metrics["run"] == "motion_moe_current"].set_index("seq")
    rows = []
    for run in metrics["run"].unique():
        if run == "old_rebuilt_default":
            continue
        run_metrics = metrics[metrics["run"] == run].set_index("seq")
        good_fp_delta = run_metrics.loc[good, "num_false_positives"] - old.loc[good, "num_false_positives"]
        bad_mota_delta = run_metrics.loc[bad, "mota"] - old.loc[bad, "mota"]
        good_mota_delta = run_metrics.loc[good, "mota"] - old.loc[good, "mota"]
        changed = delta_summary[
            (delta_summary["seq"].isin([good, bad])) &
            (delta_summary["run"] == run)
        ]["assignment_changed"].sum() if not delta_summary.empty else 0
        rows.append({
            "run": run,
            "good_mota_delta": float(good_mota_delta),
            "good_fp_delta": float(good_fp_delta),
            "bad_mota_delta": float(bad_mota_delta),
            "assignment_changes": int(changed),
        })
    checks = pd.DataFrame(rows)
    viable = checks[
        (checks["run"].str.contains("agreement_gate")) &
        (checks["good_fp_delta"] <= 0) &
        (checks["bad_mota_delta"] >= -1e-12) &
        (checks["assignment_changes"] > 0)
    ]
    lines = [
        "# Motion-Source MoE v1.1 2-Seq Diagnostic Report",
        "",
        "Scope: good `{}` and bad `{}`, first 50 frames. No 5x50 and no formal ablation.".format(good, bad),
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
        "## Agreement Gate Debug",
        "",
        gate_debug.to_markdown(index=False),
        "",
        "## Negative Change Summary",
        "",
        negative_summary.to_markdown(index=False),
        "",
        "## Required Checks",
        "",
        checks.to_markdown(index=False),
        "",
        "- Current good MOTA delta: `{:+.6f}`.".format(current.loc[good, "mota"] - old.loc[good, "mota"]),
        "- Current good FP delta: `{:+.0f}`.".format(current.loc[good, "num_false_positives"] - old.loc[good, "num_false_positives"]),
        "- v1.1 candidate satisfying no-FP-increase, bad no-harm, and nonzero assignment signal: `{}`.".format(
            "" if viable.empty else ", ".join(viable["run"].tolist())),
        "- Proceed to 5x50: `{}`.".format(not viable.empty),
    ]
    (REPORT_ROOT / "motion_source_moe_v11_2seq_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
