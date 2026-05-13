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
RUNS = ["baseline", "baseline_gmc", "old_rebuilt_default", "conflict_moe"]
METRICS = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]

DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
RESULT_ROOT = DATA_ROOT / "results"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
TABLE_ROOT = REPORT_ROOT / "tables"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"


def result_file(seq, run):
    if run == "baseline":
        return RESULT_ROOT / "geo_cross50_baseline_{}".format(seq) / "{}.txt".format(seq)
    if run == "baseline_gmc":
        return RESULT_ROOT / "geo_gmc50_gmc_{}".format(seq) / "{}.txt".format(seq)
    if run == "old_rebuilt_default":
        return RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)
    if run == "conflict_moe":
        p = RESULT_ROOT / "conflict_cross50_conflict_{}".format(seq) / "{}.txt".format(seq)
        if p.exists():
            return p
        return RESULT_ROOT / "conflict_moe2_conflict_{}".format(seq) / "{}.txt".format(seq)
    raise ValueError(run)


def old_debug_path(seq):
    p = REPORT_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    p = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError("old assignment debug missing for {}".format(seq))


def conflict_debug_path(seq):
    p = REPORT_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if p.exists():
        return p
    p = TRACK2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError("conflict assignment debug missing for {}".format(seq))


def eval_row(seq, run):
    evaluator = Evaluator(str(DATA_ROOT / "sequences"), seq, "mot")
    acc = evaluator.eval_file(str(result_file(seq, run)))
    summary = Evaluator.get_summary([acc], [run], METRICS).loc[run]
    row = {"seq": seq, "run": run, "result_file": str(result_file(seq, run))}
    for metric in METRICS:
        row[metric] = float(summary[metric])
    return row


def read_mot(path):
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "a", "b"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def read_gt(seq):
    path = DATA_ROOT / "annotations" / "{}.txt".format(seq)
    cols = ["frame", "track_id", "x", "y", "w", "h", "score", "cls", "trunc", "occ"]
    gt = pd.read_csv(path, header=None, names=cols)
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
    used_gt, used_pred = set(), set()
    if ious.size > 0:
        order = np.dstack(np.unravel_index(np.argsort(-ious.ravel()), ious.shape))[0]
        for gi, pi in order:
            if ious[gi, pi] < thresh:
                break
            if int(gi) in used_gt or int(pi) in used_pred:
                continue
            used_gt.add(int(gi))
            used_pred.add(int(pi))
    tp = len(used_gt)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def frame_effect(seq):
    gt = read_gt(seq)
    old = read_mot(result_file(seq, "old_rebuilt_default"))
    conflict = read_mot(result_file(seq, "conflict_moe"))
    rows = []
    for frame in range(1, 51):
        old_tp, old_fp, old_fn = frame_errors(gt[gt["frame"] == frame], old[old["frame"] == frame])
        cf_tp, cf_fp, cf_fn = frame_errors(gt[gt["frame"] == frame], conflict[conflict["frame"] == frame])
        old_err = old_fp + old_fn
        cf_err = cf_fp + cf_fn
        effect = "positive" if cf_err < old_err else ("negative" if cf_err > old_err else "no_effect")
        rows.append({
            "seq": seq,
            "frame": frame,
            "old_error": old_err,
            "conflict_error": cf_err,
            "error_delta_conflict_minus_old": cf_err - old_err,
            "frame_effect": effect,
        })
    return pd.DataFrame(rows)


def assignment_delta(seq, old_df, conflict_df, frame_df):
    key = ["frame", "cls_id", "stage", "track_id"]
    old_cols = key + ["matched", "assigned_det_index", "final_top1_det"]
    cf_cols = old_cols + [
        "conflict_selected_expert", "conflict_enabled", "conflict_ambiguous",
        "conflict_stopped_by_safe", "conflict_delta_norm", "final_changed_top1",
    ]
    merged = pd.merge(old_df[old_cols], conflict_df[cf_cols], on=key, suffixes=("_old", "_conflict"))
    merged["assignment_changed_vs_old"] = (
        (merged["matched_old"] != merged["matched_conflict"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_conflict"])
    ).astype(int)
    merged["top1_changed_vs_old"] = (
        merged["final_top1_det_old"] != merged["final_top1_det_conflict"]
    ).astype(int)
    merged = pd.merge(merged, frame_df[["seq", "frame", "frame_effect"]], on=["seq", "frame"], how="left") \
        if "seq" in merged.columns else merged
    merged["seq"] = seq
    if "frame_effect" not in merged.columns:
        merged = pd.merge(merged, frame_df[["frame", "frame_effect"]], on="frame", how="left")
    return merged


def summarize_conflict(seq, df):
    active = df[df["det_count"] > 0].copy()
    enabled = active[active["conflict_enabled"] > 0]
    return {
        "seq": seq,
        "active_rows": len(active),
        "ambiguous_subgraphs": int(active["conflict_ambiguous"].sum()),
        "ambiguous_ratio": float(active["conflict_ambiguous"].mean()) if len(active) else 0.0,
        "moe_enabled": int(active["conflict_enabled"].sum()),
        "moe_enabled_ratio": float(active["conflict_enabled"].mean()) if len(active) else 0.0,
        "safe_stops": int(active["conflict_stopped_by_safe"].sum()),
        "top1_changed_by_delta": int(enabled["final_changed_top1"].sum()) if len(enabled) else 0,
        "top1_changed_by_delta_ratio": float(enabled["final_changed_top1"].mean()) if len(enabled) else 0.0,
    }


def summarize_expert(seq, df):
    active = df[df["det_count"] > 0].copy()
    rows = []
    for expert, part in active.groupby("conflict_selected_expert"):
        enabled = part[part["conflict_enabled"] > 0]
        rows.append({
            "seq": seq,
            "expert": expert,
            "rows": len(part),
            "usage_ratio": float(len(part) / max(len(active), 1)),
            "ambiguous": int(part["conflict_ambiguous"].sum()),
            "enabled": int(part["conflict_enabled"].sum()),
            "enabled_ratio": float(part["conflict_enabled"].mean()) if len(part) else 0.0,
            "safe_stops": int(part["conflict_stopped_by_safe"].sum()),
            "top1_changed": int(enabled["final_changed_top1"].sum()) if len(enabled) else 0,
            "top1_changed_ratio": float(enabled["final_changed_top1"].mean()) if len(enabled) else 0.0,
            "median_delta_norm": float(enabled["conflict_delta_norm"].median()) if len(enabled) else 0.0,
        })
    return rows


def write_report(metrics, deltas, conflict_summary, expert_usage, assignment_summary, frame_summary):
    pivot = metrics.pivot(index="seq", columns="run", values=["mota", "idf1", "num_switches"])
    old = metrics[metrics["run"] == "old_rebuilt_default"].set_index("seq")
    conflict = metrics[metrics["run"] == "conflict_moe"].set_index("seq")
    gmc = metrics[metrics["run"] == "baseline_gmc"].set_index("seq")
    delta_rows = []
    for seq in SEQS:
        delta_rows.append({
            "seq": seq,
            "d_mota_vs_old": conflict.loc[seq, "mota"] - old.loc[seq, "mota"],
            "d_idf1_vs_old": conflict.loc[seq, "idf1"] - old.loc[seq, "idf1"],
            "d_ids_vs_old": conflict.loc[seq, "num_switches"] - old.loc[seq, "num_switches"],
            "d_mota_vs_gmc": conflict.loc[seq, "mota"] - gmc.loc[seq, "mota"],
            "d_idf1_vs_gmc": conflict.loc[seq, "idf1"] - gmc.loc[seq, "idf1"],
            "d_ids_vs_gmc": conflict.loc[seq, "num_switches"] - gmc.loc[seq, "num_switches"],
        })
    delta_metric = pd.DataFrame(delta_rows)
    not_worse_old = bool(
        (delta_metric["d_mota_vs_old"] >= -1e-12).all() and
        (delta_metric["d_idf1_vs_old"] >= -1e-12).all() and
        (delta_metric["d_ids_vs_old"] <= 0).all()
    )
    assignment_repro = int((assignment_summary["assignment_changed_vs_old"] > 0).sum())
    more_stable_gmc = bool(
        (delta_metric["d_mota_vs_gmc"] >= -1e-12).sum() >= 4 and
        (delta_metric["d_ids_vs_gmc"] <= 0).sum() >= 4
    )
    new_main = bool(not_worse_old and assignment_repro >= 2 and more_stable_gmc)

    lines = [
        "# Conflict-Aware Assignment MoE 5x50 Cross-Seq Report",
        "",
        "Scope: fixed 5 shortest sequences, first 50 frames only. Compared baseline, baseline + 2D GMC, old_rebuilt_default, and Conflict-Aware Assignment MoE. No other functionality was expanded.",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Metric Delta",
        "",
        delta_metric.to_markdown(index=False),
        "",
        "## Assignment Gain Summary",
        "",
        assignment_summary.to_markdown(index=False),
        "",
        "## Conflict / Ambiguity Summary",
        "",
        conflict_summary.to_markdown(index=False),
        "",
        "## Expert Usage Summary",
        "",
        expert_usage.to_markdown(index=False),
        "",
        "## Changed Assignment Effect",
        "",
        frame_summary.to_markdown(index=False),
        "",
        "## Required Answers",
        "",
        "1. Overall not worse than old_rebuilt_default: `{}`.".format(not_worse_old),
        "2. Assignment-level gain reproducible across multiple sequences: `{}` ({} / 5 sequences changed assignment).".format(assignment_repro >= 2, assignment_repro),
        "3. More stable than baseline + 2D GMC: `{}`.".format(more_stable_gmc),
        "4. Strong enough as new main research direction: `{}`.".format(new_main),
        "5. If further work is needed, tune ambiguity gate, cost correction strength, and safe expert trigger before adding functionality.",
    ]
    (REPORT_ROOT / "conflict_moe_crossseq_50f_report.md").write_text("\n".join(lines) + "\n")


def main():
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    conflict_rows = []
    expert_rows = []
    assignment_parts = []
    frame_parts = []
    for seq in SEQS:
        for run in RUNS:
            metric_rows.append(eval_row(seq, run))
        old_df = pd.read_csv(old_debug_path(seq))
        conflict_df = pd.read_csv(conflict_debug_path(seq))
        frame_df = frame_effect(seq)
        delta_df = assignment_delta(seq, old_df, conflict_df, frame_df)
        conflict_rows.append(summarize_conflict(seq, conflict_df))
        expert_rows.extend(summarize_expert(seq, conflict_df))
        assignment_parts.append(delta_df)
        frame_parts.append(frame_df)

    metrics = pd.DataFrame(metric_rows)
    conflict_summary = pd.DataFrame(conflict_rows)
    expert_usage = pd.DataFrame(expert_rows)
    deltas = pd.concat(assignment_parts, ignore_index=True)
    frames = pd.concat(frame_parts, ignore_index=True)
    changed = deltas[deltas["assignment_changed_vs_old"] > 0].copy()
    assignment_summary = deltas.groupby("seq").agg(
        common_rows=("assignment_changed_vs_old", "size"),
        assignment_changed_vs_old=("assignment_changed_vs_old", "sum"),
        top1_changed_vs_old=("top1_changed_vs_old", "sum"),
        moe_enabled=("conflict_enabled", "sum"),
        safe_stops=("conflict_stopped_by_safe", "sum"),
    ).reset_index()
    effect = changed.groupby(["seq", "frame_effect"]).size().reset_index(name="changed_assignment_rows")
    assignment_summary = pd.merge(assignment_summary, effect.pivot(index="seq", columns="frame_effect", values="changed_assignment_rows").fillna(0).reset_index(), on="seq", how="left").fillna(0)

    metrics.to_csv(TABLE_ROOT / "metrics_crossseq_50f.csv", index=False)
    assignment_summary.to_csv(TABLE_ROOT / "assignment_gain_summary.csv", index=False)
    expert_usage.to_csv(TABLE_ROOT / "expert_usage_summary.csv", index=False)
    conflict_summary.to_csv(TABLE_ROOT / "ambiguity_conflict_summary.csv", index=False)
    changed.to_csv(TABLE_ROOT / "changed_assignment_rows.csv", index=False)
    frames.to_csv(TABLE_ROOT / "frame_effect_vs_old.csv", index=False)
    write_report(metrics, deltas, conflict_summary, expert_usage, assignment_summary, frames.groupby(["seq", "frame_effect"]).size().reset_index(name="frames"))
    print("report={}".format(REPORT_ROOT / "conflict_moe_crossseq_50f_report.md"))


if __name__ == "__main__":
    main()
