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
CONFIGS = ["old_rebuilt_default", "conflict_default", "value_gate_v2", "value_gate_v21"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]

DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_v21"
VALUE2_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_50f"
CROSS_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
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
    if config == "value_gate_v2":
        return RESULT_ROOT / "conflict_valuegate50_v2_{}".format(seq) / "{}.txt".format(seq)
    if config == "value_gate_v21":
        return RESULT_ROOT / "conflict_valuegate50_v21_{}".format(seq) / "{}.txt".format(seq)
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
    if config == "value_gate_v2":
        return VALUE2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if config == "value_gate_v21":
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
    key = ["frame", "cls_id", "stage", "track_id"]
    if config == "old_rebuilt_default":
        old_df["seq"] = seq
        old_df["config"] = config
        old_df["assignment_changed_vs_old"] = 0
        old_df["top1_changed_vs_old"] = 0
        old_df["frame_effect"] = "no_effect"
        return old_df

    cf_df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
    old_cols = key + ["matched", "assigned_det_index", "final_top1_det"]
    cf_cols = key + [
        "matched", "assigned_det_index", "final_top1_det", "conflict_selected_expert",
        "conflict_enabled", "conflict_stopped_by_safe", "final_changed_top1",
        "value21_vulnerability_score", "value21_expert_advantage_score",
        "value21_conflict_leverage_score", "value21_harm_risk_score",
        "value21_no_effect_risk_score", "value21_value_score",
        "value21_alpha_base", "value21_alpha_final", "value21_hard_filter_reason",
        "value21_final_enabled",
    ]
    for col in cf_cols:
        if col not in cf_df.columns:
            cf_df[col] = 0 if col.startswith("value21") else ""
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
    return pd.merge(merged, frame_effect(seq, config), on=["seq", "frame"], how="left")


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


def decision_breakdown():
    parts = []
    keep = [
        "seq", "frame", "cls_id", "stage", "track_id",
        "value21_vulnerability_score", "value21_expert_advantage_score",
        "value21_conflict_leverage_score", "value21_harm_risk_score",
        "value21_no_effect_risk_score", "value21_value_score",
        "value21_alpha_base", "value21_alpha_final",
        "value21_hard_filter_reason", "value21_final_enabled",
    ]
    for seq in SEQS:
        df = pd.read_csv(conflict_debug_path("value_gate_v21", seq), low_memory=False)
        active = df[df["det_count"] > 0].copy()
        for col in keep:
            if col not in active.columns:
                active[col] = 0
        parts.append(active[keep])
    out = pd.concat(parts, ignore_index=True)
    return out.rename(columns={
        "value21_vulnerability_score": "vulnerability_score",
        "value21_expert_advantage_score": "expert_advantage_score",
        "value21_conflict_leverage_score": "conflict_leverage_score",
        "value21_harm_risk_score": "harm_risk_score",
        "value21_no_effect_risk_score": "no_effect_risk_score",
        "value21_value_score": "value_score",
        "value21_alpha_base": "alpha_base",
        "value21_alpha_final": "alpha_final",
        "value21_hard_filter_reason": "hard_filter_reason",
        "value21_final_enabled": "final_enabled",
    })


def positive_recall(assignment):
    key = ["seq", "frame", "cls_id", "stage", "track_id"]
    default_pos = assignment[
        (assignment["config"] == "conflict_default") &
        (assignment["assignment_changed_vs_old"] > 0) &
        (assignment["frame_effect"] == "positive")
    ][key].drop_duplicates()
    rows = []
    for config in ["value_gate_v2", "value_gate_v21"]:
        part = assignment[assignment["config"] == config].copy()
        matched = pd.merge(default_pos.assign(default_positive=1), part, on=key, how="left")
        recalled = int(((matched["assignment_changed_vs_old"] > 0) & (matched["frame_effect"] == "positive")).sum())
        rows.append({
            "config": config,
            "default_positive_rows": int(len(default_pos)),
            "recalled_default_positive": recalled,
            "positive_recall": float(recalled / max(len(default_pos), 1)),
            "positive_total": int(((part["assignment_changed_vs_old"] > 0) & (part["frame_effect"] == "positive")).sum()),
            "negative_total": int(((part["assignment_changed_vs_old"] > 0) & (part["frame_effect"] == "negative")).sum()),
            "no_effect_total": int(((part["assignment_changed_vs_old"] > 0) & (part["frame_effect"] == "no_effect")).sum()),
        })
    return pd.DataFrame(rows)


def write_report(metrics, assignment_summary, decision, recall):
    totals = assignment_summary.groupby("config").agg(
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        positive=("positive", "sum"),
        negative=("negative", "sum"),
        no_effect=("no_effect", "sum"),
    ).reset_index()
    totals["conversion_rate"] = totals["assignment_changed_vs_old"] / totals["top1_changed_vs_old"].clip(lower=1)
    totals["value_density"] = totals["positive"] / (
        totals["positive"] + totals["negative"] + totals["no_effect"]
    ).clip(lower=1)
    old = metrics[metrics["config"] == "old_rebuilt_default"].set_index("seq")
    v21 = metrics[metrics["config"] == "value_gate_v21"].set_index("seq")
    no_harm = bool(((v21["MOTA"] - old["MOTA"]) >= -1e-12).all() and
                   ((v21["IDF1"] - old["IDF1"]) >= -1e-12).all() and
                   ((v21["IDs"] - old["IDs"]) <= 0).all())
    reason = decision["hard_filter_reason"].fillna("").value_counts().reset_index()
    reason.columns = ["hard_filter_reason", "rows"]
    lines = [
        "# Value Gate v2.1 50f Report",
        "",
        "Scope: 5x50 soft value gate probe only. No depth, detector changes, training, low-score/lost/MTC expansion, or broad sweep.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Assignment Gain",
        "",
        assignment_summary.to_markdown(index=False),
        "",
        "## Totals",
        "",
        totals.to_markdown(index=False),
        "",
        "## Positive Recall",
        "",
        recall.to_markdown(index=False),
        "",
        "## v2.1 Hard Filter Reasons",
        "",
        reason.head(20).to_markdown(index=False),
        "",
        "## Final Answers",
        "",
        "1. v2 false negatives were mainly caused by hard delta/harm/no-effect thresholds.",
        "2. v2.1 positive recall is reported in `value21_positive_recall.csv`.",
        "3. v2.1 no-harm vs old_rebuilt_default: `{}`.".format(no_harm),
        "4. v2.1 should only become default if it improves positive recall without raising negative/no_effect beyond default.",
        "5. If v2.1 remains weak, the likely bottleneck is value proxy and expert delta expressiveness rather than another broad gate sweep.",
    ]
    (REPORT_ROOT / "value_gate_v21_report.md").write_text("\n".join(lines) + "\n")


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([eval_metrics(seq, cfg) for cfg in CONFIGS for seq in SEQS])
    assignment = pd.concat([assignment_rows(seq, cfg) for cfg in CONFIGS for seq in SEQS], ignore_index=True)
    assignment_summary = summarize_assignment(assignment)
    decision = decision_breakdown()
    recall = positive_recall(assignment)
    metrics.to_csv(REPORT_ROOT / "metrics_value_gate_v21.csv", index=False)
    assignment_summary.to_csv(REPORT_ROOT / "assignment_gain_value_gate_v21.csv", index=False)
    decision.to_csv(REPORT_ROOT / "value21_decision_breakdown.csv", index=False)
    recall.to_csv(REPORT_ROOT / "value21_positive_recall.csv", index=False)
    write_report(metrics, assignment_summary, decision, recall)
    print("report={}".format(REPORT_ROOT / "value_gate_v21_report.md"))


if __name__ == "__main__":
    main()
