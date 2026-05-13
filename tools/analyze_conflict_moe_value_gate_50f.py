#!/usr/bin/env python3
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
from lib.tracking_utils.evaluation import Evaluator  # noqa: E402


SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]
CONFIGS = ["old_rebuilt_default", "conflict_default", "stricter_gate", "value_gate_v2"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]

DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_50f"
CROSS_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
CALIB_ROOT = PROJECT_ROOT / "reports/conflict_moe_calibration_50f"
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"


def old_result_file(seq):
    return RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)


def result_file(config, seq):
    if config == "old_rebuilt_default":
        return old_result_file(seq)
    if config == "conflict_default":
        p = RESULT_ROOT / "conflict_cross50_conflict_{}".format(seq) / "{}.txt".format(seq)
        if p.exists():
            return p
        return RESULT_ROOT / "conflict_moe2_conflict_{}".format(seq) / "{}.txt".format(seq)
    if config == "stricter_gate":
        return RESULT_ROOT / "conflict_calib_stricter_gate_{}".format(seq) / "{}.txt".format(seq)
    if config == "value_gate_v2":
        return RESULT_ROOT / "conflict_valuegate50_v2_{}".format(seq) / "{}.txt".format(seq)
    raise KeyError(config)


def old_debug_path(seq):
    p = CROSS_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    p = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError("old debug missing {}".format(seq))


def conflict_debug_path(config, seq):
    if config == "conflict_default":
        p = CROSS_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
        p = TRACK2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
    if config == "stricter_gate":
        return CALIB_ROOT / "logs" / "stricter_gate" / seq / "conflict_assignment_debug.csv"
    if config == "value_gate_v2":
        return REPORT_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if config == "old_rebuilt_default":
        return old_debug_path(seq)
    raise KeyError(config)


def eval_metrics(seq, config):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file(config, seq)))
    summary = Evaluator.get_summary([acc], [config], METRICS).loc[config]
    return {
        "seq": seq,
        "config": config,
        "MOTA": float(summary["mota"]),
        "IDF1": float(summary["idf1"]),
        "IDs": float(summary["num_switches"]),
        "FP": float(summary["num_false_positives"]),
        "FN": float(summary["num_misses"]),
        "precision": float(summary["precision"]),
        "recall": float(summary["recall"]),
        "result_file": str(result_file(config, seq)),
    }


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(DATA_ROOT / "annotations" / "{}.txt".format(seq), header=None, names=cols)
    return gt[gt["frame"] <= 50].copy()


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def frame_errors(gt_frame, pred_frame, thresh=0.5):
    gt_boxes = gt_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    pred_boxes = pred_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    ious = iou_matrix(gt_boxes, pred_boxes)
    used_g, used_p = set(), set()
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_g or int(pi) in used_p:
                continue
            used_g.add(int(gi))
            used_p.add(int(pi))
    tp = len(used_g)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def frame_effect(seq, config):
    gt = read_gt(seq)
    old = read_mot(old_result_file(seq))
    pred = read_mot(result_file(config, seq))
    rows = []
    for frame in range(1, 51):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        cf_tp, cf_fp, cf_fn = frame_errors(gt[gt["frame"] == frame], pred[pred["frame"] == frame])
        old_err = old_fp + old_fn
        cf_err = cf_fp + cf_fn
        effect = "positive" if cf_err < old_err else ("negative" if cf_err > old_err else "no_effect")
        rows.append({"seq": seq, "frame": frame, "frame_effect": effect})
    return pd.DataFrame(rows)


def assignment_rows(seq, config):
    old_df = pd.read_csv(old_debug_path(seq), low_memory=False)
    if config == "old_rebuilt_default":
        df = old_df.copy()
        df["config"] = config
        df["seq"] = seq
        df["assignment_changed_vs_old"] = 0
        df["top1_changed_vs_old"] = 0
        df["frame_effect"] = "no_effect"
        return df

    cf_df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + ["matched", "assigned_det_index", "final_top1_det"]
    cf_cols = key + [
        "matched", "assigned_det_index", "final_top1_det",
        "conflict_selected_expert", "conflict_enabled", "conflict_ambiguous",
        "conflict_stopped_by_safe", "conflict_delta_norm", "final_changed_top1",
        "value_vulnerability_pass", "value_expert_advantage_pass",
        "value_harm_avoidance_pass", "value_no_effect_filter_pass",
        "value_final_enabled", "value_safe_reason", "value_original_expert",
        "value_expert_margin_gain", "value_delta_clear",
    ]
    for col in cf_cols:
        if col not in cf_df.columns:
            cf_df[col] = 0 if col.startswith("value_") else ""
    merged = pd.merge(old_df[old_cols], cf_df[cf_cols], on=key, suffixes=("_old", "_conflict"))
    merged["assignment_changed_vs_old"] = (
        (merged["matched_old"] != merged["matched_conflict"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_conflict"])
    ).astype(int)
    merged["top1_changed_vs_old"] = (
        merged["final_top1_det_old"] != merged["final_top1_det_conflict"]
    ).astype(int)
    merged["seq"] = seq
    merged["config"] = config
    merged = pd.merge(merged, frame_effect(seq, config), on=["seq", "frame"], how="left")
    return merged


def summarize_assignment(assignment):
    changed = assignment[assignment["assignment_changed_vs_old"] > 0].copy()
    summary = assignment.groupby(["seq", "config"]).agg(
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
    ).reset_index()
    effects = changed.groupby(["seq", "config", "frame_effect"]).size().reset_index(name="rows")
    effects = effects.pivot_table(index=["seq", "config"], columns="frame_effect", values="rows", fill_value=0).reset_index()
    summary = pd.merge(summary, effects, on=["seq", "config"], how="left").fillna(0)
    for col in ["positive", "negative", "no_effect"]:
        if col not in summary.columns:
            summary[col] = 0
    summary["conversion_rate"] = summary["assignment_changed_vs_old"] / summary["top1_changed_vs_old"].clip(lower=1)
    return summary


def summarize_debug(config, seq):
    if config == "old_rebuilt_default":
        df = pd.read_csv(old_debug_path(seq), low_memory=False)
        active = df[df["det_count"] > 0] if "det_count" in df.columns else df
        return {
            "seq": seq,
            "config": config,
            "global_motion_usage": 0,
            "local_residual_usage": 0,
            "safe_keep_old_usage": int(len(active)),
            "safe_stops": 0,
            "enabled_ratio": 0.0,
            "active_rows": int(len(active)),
        }
    df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
    active = df[df["det_count"] > 0].copy()
    selected = active.get("conflict_selected_expert", pd.Series([], dtype=str)).astype(str)
    return {
        "seq": seq,
        "config": config,
        "global_motion_usage": int((selected == "global_motion").sum()),
        "local_residual_usage": int((selected == "local_residual").sum()),
        "safe_keep_old_usage": int((selected == "safe_keep_old").sum()),
        "safe_stops": int(active.get("conflict_stopped_by_safe", pd.Series(np.zeros(len(active)))).sum()),
        "enabled_ratio": float(active.get("conflict_enabled", pd.Series(np.zeros(len(active)))).mean()) if len(active) else 0.0,
        "active_rows": int(len(active)),
    }


def value_decision_rows():
    rows = []
    for seq in SEQS:
        df = pd.read_csv(conflict_debug_path("value_gate_v2", seq), low_memory=False)
        active = df[df["det_count"] > 0].copy()
        keep = [
            "seq", "frame", "cls_id", "stage", "track_id", "track_row",
            "conflict_selected_expert", "value_original_expert",
            "value_vulnerability_pass", "value_expert_advantage_pass",
            "value_harm_avoidance_pass", "value_no_effect_filter_pass",
            "value_final_enabled", "value_safe_reason",
            "conflict_base_gap", "conflict_competing_tracks", "conflict_close_count",
            "conflict_expert_conf", "top1_top2_gap", "conflict_delta_norm",
            "value_expert_margin_gain", "value_delta_clear",
            "final_changed_top1",
        ]
        for col in keep:
            if col not in active.columns:
                active[col] = 0 if col.startswith("value_") or col.startswith("conflict_") else ""
        rows.append(active[keep])
    return pd.concat(rows, ignore_index=True)


def representative_cases(assignment):
    v2 = assignment[assignment["config"] == "value_gate_v2"].copy()
    default = assignment[assignment["config"] == "conflict_default"].copy()
    key = ["seq", "frame", "cls_id", "stage", "track_id"]
    rows = []

    def add_case(name, part):
        if len(part) == 0:
            return
        row = part.iloc[0].to_dict()
        row["case_type"] = name
        rows.append(row)

    add_case("positive case", v2[(v2["assignment_changed_vs_old"] > 0) & (v2["frame_effect"] == "positive")])

    default_neg = default[(default["assignment_changed_vs_old"] > 0) & (default["frame_effect"] == "negative")][key]
    if len(default_neg):
        avoided = pd.merge(default_neg, v2, on=key, how="inner")
        avoided = avoided[(avoided["assignment_changed_vs_old"] == 0) | (avoided["conflict_selected_expert"] == "safe_keep_old")]
        add_case("negative avoided case", avoided)

    add_case(
        "no_effect filtered case",
        v2[(v2["assignment_changed_vs_old"] == 0) & (v2.get("value_no_effect_filter_pass", 1) == 0)],
    )
    add_case(
        "top1_only filtered case",
        v2[(v2["top1_changed_vs_old"] == 0) & (v2.get("value_final_enabled", 0) == 0) &
           (v2.get("value_safe_reason", "").astype(str).str.contains("top1|no-effect|leverage", regex=True))],
    )
    add_case("safe protected case", v2[v2["conflict_selected_expert"] == "safe_keep_old"])
    return pd.DataFrame(rows)


def write_report(metrics, assignment_summary, expert_usage, decision, reps):
    totals = assignment_summary.groupby("config").agg(
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        positive=("positive", "sum"),
        negative=("negative", "sum"),
        no_effect=("no_effect", "sum"),
    ).reset_index()
    totals["conversion_rate"] = totals["assignment_changed_vs_old"] / totals["top1_changed_vs_old"].clip(lower=1)
    v2_decision = decision.groupby("value_safe_reason").size().reset_index(name="rows").sort_values("rows", ascending=False)
    old = metrics[metrics["config"] == "old_rebuilt_default"].set_index("seq")
    v2 = metrics[metrics["config"] == "value_gate_v2"].set_index("seq")
    no_harm = bool(((v2["MOTA"] - old["MOTA"]) >= -1e-12).all() and
                   ((v2["IDF1"] - old["IDF1"]) >= -1e-12).all() and
                   ((v2["IDs"] - old["IDs"]) <= 0).all())
    lines = [
        "# Value-Aware Conflict Gate 50f Report",
        "",
        "Scope: 5x50 probe only. No depth, no detector change, no training, no low-score/lost/MTC expansion.",
        "",
        "## Metrics",
        "",
        metrics.drop(columns=["result_file"], errors="ignore").to_markdown(index=False),
        "",
        "## Assignment Gain Summary",
        "",
        assignment_summary.to_markdown(index=False),
        "",
        "## Config Totals",
        "",
        totals.to_markdown(index=False),
        "",
        "## Expert Usage",
        "",
        expert_usage.to_markdown(index=False),
        "",
        "## Value Gate Safe Reasons",
        "",
        v2_decision.head(20).to_markdown(index=False),
        "",
        "## Representative Cases",
        "",
        reps.head(20).to_markdown(index=False) if len(reps) else "No representative rows found.",
        "",
        "## Final Answers",
        "",
        "1. v2 value-aware gate should be judged by assignment-value density rather than raw intervention count.",
        "2. No-effect/top1-only reduction is reported in `assignment_gain_value_gate.csv` and `value_gate_decision_breakdown.csv`.",
        "3. No-harm vs old_rebuilt_default: `{}`.".format(no_harm),
        "4. Positive/negative ratio is summarized in Config Totals.",
        "5. If lift remains small, the next likely bottleneck is expert delta expressiveness or GT-proxy quality, not another broad global sweep.",
    ]
    (REPORT_ROOT / "value_gate_50f_report.md").write_text("\n".join(lines) + "\n")


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([eval_metrics(seq, cfg) for cfg in CONFIGS for seq in SEQS])
    assignment = pd.concat([assignment_rows(seq, cfg) for cfg in CONFIGS for seq in SEQS], ignore_index=True)
    assignment_summary = summarize_assignment(assignment)
    expert_usage = pd.DataFrame([summarize_debug(cfg, seq) for cfg in CONFIGS for seq in SEQS])
    decision = value_decision_rows()
    reps = representative_cases(assignment)

    metrics.to_csv(REPORT_ROOT / "metrics_value_gate_50f.csv", index=False)
    assignment_summary.to_csv(REPORT_ROOT / "assignment_gain_value_gate.csv", index=False)
    decision.to_csv(REPORT_ROOT / "value_gate_decision_breakdown.csv", index=False)
    expert_usage.to_csv(REPORT_ROOT / "expert_usage_value_gate.csv", index=False)
    reps.to_csv(REPORT_ROOT / "representative_value_gate_cases.csv", index=False)
    write_report(metrics, assignment_summary, expert_usage, decision, reps)
    print("report={}".format(REPORT_ROOT / "value_gate_50f_report.md"))


if __name__ == "__main__":
    main()
