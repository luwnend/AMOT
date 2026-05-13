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
CONFIGS = [
    "old_rebuilt_default",
    "conflict_default",
    "value_gate_v21",
    "delta_shape_mild",
    "delta_shape_mid",
    "delta_shape_strong",
]
DELTA_CONFIGS = ["delta_shape_mild", "delta_shape_mid", "delta_shape_strong"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]

DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_delta_shaping_50f"
CROSS_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
VALUE21_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_v21"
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
    if config == "value_gate_v21":
        return RESULT_ROOT / "conflict_valuegate50_v21_{}".format(seq) / "{}.txt".format(seq)
    if config in DELTA_CONFIGS:
        return RESULT_ROOT / "conflict_delta50_{}_{}".format(config, seq) / "{}.txt".format(seq)
    raise KeyError(config)


def old_debug_path(seq):
    p = CROSS_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    p = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError(seq)


def conflict_debug_path(config, seq):
    if config == "conflict_default":
        p = CROSS_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
        return TRACK2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if config == "value_gate_v21":
        return VALUE21_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if config in DELTA_CONFIGS:
        return REPORT_ROOT / "logs" / config / seq / "conflict_assignment_debug.csv"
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
        "matched", "assigned_det_index", "final_top1_det",
        "conflict_selected_expert", "conflict_enabled", "conflict_stopped_by_safe",
        "conflict_base_gap", "conflict_competing_tracks", "conflict_leverage_score",
        "conflict_confidence_scale", "conflict_delta_norm", "conflict_delta_norm_before",
        "conflict_delta_norm_after", "conflict_max_delta_clip_applied", "final_changed_top1",
    ]
    for col in cf_cols:
        if col not in cf_df.columns:
            cf_df[col] = 0 if col.startswith("conflict_") or col == "final_changed_top1" else ""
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
    denom = summary["positive"] + summary["negative"] + summary["no_effect"]
    summary["value_density"] = summary["positive"] / denom.clip(lower=1)
    return summary


def delta_debug_rows(assignment):
    rows = []
    delta = assignment[assignment["config"].isin(DELTA_CONFIGS)].copy()
    delta["assignment_effect"] = "unchanged"
    changed = delta["assignment_changed_vs_old"] > 0
    delta.loc[changed, "assignment_effect"] = delta.loc[changed, "frame_effect"]
    keep = [
        "seq", "frame", "track_id", "config", "conflict_selected_expert",
        "conflict_base_gap", "conflict_competing_tracks", "conflict_leverage_score",
        "conflict_confidence_scale", "conflict_delta_norm_before", "conflict_delta_norm_after",
        "conflict_max_delta_clip_applied", "conflict_enabled", "assignment_effect",
    ]
    out = delta[keep].copy()
    return out.rename(columns={
        "conflict_selected_expert": "expert",
        "conflict_base_gap": "base_top_gap",
        "conflict_competing_tracks": "competing_tracks",
        "conflict_leverage_score": "leverage_score",
        "conflict_confidence_scale": "confidence_scale",
        "conflict_delta_norm_before": "delta_norm_before",
        "conflict_delta_norm_after": "delta_norm_after",
        "conflict_max_delta_clip_applied": "max_delta_clip_applied",
        "conflict_enabled": "final_enabled",
    })


def expert_delta_summary(debug):
    active = debug[debug["final_enabled"] > 0].copy()
    changed = active[active["assignment_effect"].isin(["positive", "negative", "no_effect"])].copy()
    top1 = active[active["assignment_effect"] == "unchanged"].copy()
    rows = []
    for expert, part in active.groupby("expert"):
        if expert == "" or pd.isna(expert):
            continue
        cpart = changed[changed["expert"] == expert]
        tpart = top1[top1["expert"] == expert]
        rows.append({
            "expert": expert,
            "positive": int((cpart["assignment_effect"] == "positive").sum()),
            "negative": int((cpart["assignment_effect"] == "negative").sum()),
            "no_effect": int((cpart["assignment_effect"] == "no_effect").sum()),
            "top1_only": int(len(tpart)),
            "average_delta_before": float(part["delta_norm_before"].mean()),
            "average_delta_after": float(part["delta_norm_after"].mean()),
            "conversion_rate": float(len(cpart) / max(len(part), 1)),
        })
    return pd.DataFrame(rows)


def write_report(metrics, assignment_summary, expert_summary):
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
    lines = [
        "# Conflict-MoE Delta-Shaping 50f Report",
        "",
        "Scope: three Delta-Shaping configs only. No new expert, no new gate, no depth, no detector changes, no training.",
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
        "## Expert Delta-Shaping Summary",
        "",
        expert_summary.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "1. Compare Delta-Shaping against conflict_default and value_gate_v21 by positive count, negative count, no_effect, and value density.",
        "2. If a shaped config preserves at least v2.1 positive count while improving value density over default, it is a better candidate than pure value gating.",
        "3. If all shaped configs remain close to default, the bottleneck is likely value proxy/subgraph selection rather than simple delta shape.",
    ]
    (REPORT_ROOT / "delta_shaping_report.md").write_text("\n".join(lines) + "\n")


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([eval_metrics(seq, cfg) for cfg in CONFIGS for seq in SEQS])
    assignment = pd.concat([assignment_rows(seq, cfg) for cfg in CONFIGS for seq in SEQS], ignore_index=True)
    assignment_summary = summarize_assignment(assignment)
    debug = delta_debug_rows(assignment)
    expert_summary = expert_delta_summary(debug)
    metrics.to_csv(REPORT_ROOT / "metrics_delta_shaping_50f.csv", index=False)
    assignment_summary.to_csv(REPORT_ROOT / "assignment_gain_delta_shaping.csv", index=False)
    debug.to_csv(REPORT_ROOT / "delta_shaping_debug.csv", index=False)
    expert_summary.to_csv(REPORT_ROOT / "expert_delta_shaping_summary.csv", index=False)
    write_report(metrics, assignment_summary, expert_summary)
    print("report={}".format(REPORT_ROOT / "delta_shaping_report.md"))


if __name__ == "__main__":
    main()
