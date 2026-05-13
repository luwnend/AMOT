#!/usr/bin/env python3
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data/VisDrone2019/test_dev"
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_gain_profiling_50f"
CALIB_ROOT = PROJECT_ROOT / "reports/conflict_moe_calibration_50f"
CROSS_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f"
ATTR_ROOT = PROJECT_ROOT / "reports/flow_moe_attribution_2seq"
TRACK2_ROOT = PROJECT_ROOT / "reports/conflict_moe_tracking_2seq"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]
CONFIGS = ["default", "stricter_gate"]


def old_debug_path(seq):
    p = CROSS_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    p = ATTR_ROOT / "logs" / seq / "old_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError("old debug missing {}".format(seq))


def conflict_debug_path(config, seq):
    if config == "default":
        p = CROSS_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
        p = TRACK2_ROOT / "logs" / seq / "conflict_assignment_debug.csv"
        if p.exists():
            return p
    p = CALIB_ROOT / "logs" / config / seq / "conflict_assignment_debug.csv"
    if p.exists():
        return p
    raise FileNotFoundError("conflict debug missing {} {}".format(config, seq))


def result_file(config, seq):
    if config == "default":
        p = PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / "conflict_cross50_conflict_{}".format(seq) / "{}.txt".format(seq)
        if p.exists():
            return p
        return PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / "conflict_moe2_conflict_{}".format(seq) / "{}.txt".format(seq)
    return PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / "conflict_calib_{}_{}".format(config, seq) / "{}.txt".format(seq)


def old_result_file(seq):
    return PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)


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


def parse_tlwh(value):
    if value is None or not isinstance(value, str) or not value:
        return None
    try:
        vals = [float(x) for x in value.split("|")[:4]]
        return np.asarray(vals, dtype=float)
    except Exception:
        return None


def best_gt_iou_for_box(gt_frame, box):
    if box is None or len(gt_frame) == 0:
        return 0.0
    gt_boxes = gt_frame[["x", "y", "w", "h"]].to_numpy(dtype=float)
    return float(iou_matrix(np.asarray([box], dtype=float), gt_boxes).max())


def build_profiles():
    all_rows = []
    for config in CONFIGS:
        for seq in SEQS:
            old_df = pd.read_csv(old_debug_path(seq), low_memory=False)
            cf_df = pd.read_csv(conflict_debug_path(config, seq), low_memory=False)
            frame_df = frame_effect(seq, config)
            gt = read_gt(seq)
            key = ["frame", "cls_id", "stage", "track_id"]
            old_cols = key + ["matched", "assigned_det_index", "final_top1_det", "assigned_det_tlwh"]
            cf_cols = key + [
                "matched", "assigned_det_index", "final_top1_det", "assigned_det_tlwh",
                "conflict_selected_expert", "conflict_enabled", "conflict_ambiguous",
                "conflict_stopped_by_safe", "conflict_ambiguity_score", "conflict_base_gap",
                "conflict_close_count", "conflict_competing_tracks", "conflict_detection_score_gap",
                "conflict_expert_conf", "top1_top2_gap", "conflict_alpha", "conflict_delta_norm",
                "base_top_gap", "final_top_gap", "conflict_delta_min", "conflict_delta_max",
                "base_top1_cost", "base_top2_cost", "final_top1_cost", "final_top2_cost",
                "final_changed_top1", "conflict_flow_expert", "routing_reason",
                "max_score", "residual_magnitude", "direction_consistency",
                "det_count", "assigned_det_score",
            ]
            merged = pd.merge(old_df[old_cols], cf_df[cf_cols], on=key, suffixes=("_old", "_conflict"))
            merged["config"] = config
            merged["seq"] = seq
            merged["assignment_changed_vs_old"] = (
                (merged["matched_old"] != merged["matched_conflict"]) |
                (merged["assigned_det_index_old"] != merged["assigned_det_index_conflict"])
            ).astype(int)
            merged["top1_changed_vs_old"] = (
                merged["final_top1_det_old"] != merged["final_top1_det_conflict"]
            ).astype(int)
            merged = pd.merge(merged, frame_df, on=["seq", "frame"], how="left")
            gt_by_frame = {int(f): part for f, part in gt.groupby("frame")}
            old_better = []
            new_better = []
            gt_delta = []
            likely_old_wrong = []
            for _, row in merged.iterrows():
                gtf = gt_by_frame.get(int(row["frame"]), gt.iloc[0:0])
                old_iou = best_gt_iou_for_box(gtf, parse_tlwh(row.get("assigned_det_tlwh_old", "")))
                new_iou = best_gt_iou_for_box(gtf, parse_tlwh(row.get("assigned_det_tlwh_conflict", "")))
                old_better.append(old_iou)
                new_better.append(new_iou)
                gt_delta.append(new_iou - old_iou)
                likely_old_wrong.append(int(old_iou < 0.5 and new_iou > old_iou + 0.05))
            merged["old_assignment_best_gt_iou"] = old_better
            merged["new_assignment_best_gt_iou"] = new_better
            merged["gt_iou_delta_new_minus_old"] = gt_delta
            merged["old_assignment_likely_wrong"] = likely_old_wrong
            all_rows.append(merged)
    df = pd.concat(all_rows, ignore_index=True)
    df["profile_class"] = "other"
    changed = df["assignment_changed_vs_old"] > 0
    df.loc[changed & (df["frame_effect"] == "positive"), "profile_class"] = "positive"
    df.loc[changed & (df["frame_effect"] == "negative"), "profile_class"] = "negative"
    df.loc[changed & (df["frame_effect"] == "no_effect"), "profile_class"] = "no_effect"
    df.loc[(~changed) & (df["top1_changed_vs_old"] > 0), "profile_class"] = "top1_only"
    df.loc[(~changed) & (df["top1_changed_vs_old"] == 0) & (df["conflict_enabled"] > 0), "profile_class"] = "enabled_no_top1"
    df.loc[df["conflict_selected_expert"] == "safe_keep_old", "profile_class"] = "safe"
    return df


PROFILE_COLUMNS = [
    "config", "seq", "frame", "cls_id", "stage", "track_id", "profile_class",
    "conflict_selected_expert", "conflict_flow_expert", "conflict_ambiguity_score",
    "conflict_base_gap", "base_top_gap", "final_top_gap", "conflict_close_count",
    "det_count", "conflict_competing_tracks", "conflict_detection_score_gap",
    "conflict_expert_conf", "top1_top2_gap", "max_score", "conflict_alpha",
    "conflict_delta_norm", "conflict_delta_min", "conflict_delta_max",
    "base_top1_cost", "base_top2_cost", "final_top1_cost", "final_top2_cost",
    "assignment_changed_vs_old", "top1_changed_vs_old", "frame_effect",
    "old_assignment_likely_wrong", "gt_iou_delta_new_minus_old",
    "old_assignment_best_gt_iou", "new_assignment_best_gt_iou",
    "residual_magnitude", "direction_consistency", "assigned_det_score",
]


def summarize_profiles(df):
    rows = []
    for klass, part in df.groupby("profile_class"):
        rows.append({
            "profile_class": klass,
            "rows": len(part),
            "seqs": ",".join(sorted(part["seq"].unique())),
            "global_motion": int((part["conflict_selected_expert"] == "global_motion").sum()),
            "local_residual": int((part["conflict_selected_expert"] == "local_residual").sum()),
            "safe_keep_old": int((part["conflict_selected_expert"] == "safe_keep_old").sum()),
            "median_ambiguity": float(part["conflict_ambiguity_score"].median()) if len(part) else 0.0,
            "median_base_gap": float(part["conflict_base_gap"].median()) if len(part) else 0.0,
            "median_conf": float(part["conflict_expert_conf"].median()) if len(part) else 0.0,
            "median_alpha": float(part["conflict_alpha"].median()) if len(part) else 0.0,
            "median_delta_norm": float(part["conflict_delta_norm"].median()) if len(part) else 0.0,
            "median_competing_tracks": float(part["conflict_competing_tracks"].median()) if len(part) else 0.0,
            "likely_old_wrong_rate": float(part["old_assignment_likely_wrong"].mean()) if len(part) else 0.0,
            "median_gt_iou_delta": float(part["gt_iou_delta_new_minus_old"].median()) if len(part) else 0.0,
        })
    return pd.DataFrame(rows)


def write_outputs(df):
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    profile_map = {
        "positive": "positive_gain_profile.csv",
        "negative": "negative_gain_profile.csv",
        "no_effect": "no_effect_profile.csv",
        "top1_only": "top1_only_profile.csv",
        "safe": "safe_profile.csv",
    }
    for klass, filename in profile_map.items():
        part = df[df["profile_class"] == klass][PROFILE_COLUMNS].copy()
        part.to_csv(REPORT_ROOT / filename, index=False)
    df[df["profile_class"] == "enabled_no_top1"][PROFILE_COLUMNS].to_csv(
        REPORT_ROOT / "enabled_no_top1_profile.csv", index=False)

    summary = summarize_profiles(df)
    summary.to_csv(REPORT_ROOT / "profile_summary.csv", index=False)
    write_gate_design(summary)
    write_report(summary, df)


def write_gate_design(summary):
    text = """# Value-Aware Conflict Gate v2 Design

## Goal

Replace the broad ambiguity gate with a value-aware gate that asks whether a local conflict is likely to change the final assignment in a helpful direction.

## Proposed Gate

### 1. Vulnerability Condition

Enable MoE only when old stable is vulnerable:

- `base_top_gap <= tau_vulnerable_gap`, with a stricter threshold than the current broad ambiguity gate.
- or `competing_tracks >= 2` and the same detection is top-1 for multiple tracks.
- or `close_candidate_count >= 2` and the candidate score gap is small.
- prioritize stages/rows where the track is actually matchable and not already protected by a very large final margin.

### 2. Expert Advantage Condition

Require the selected expert to show a candidate-level advantage:

- expert confidence above threshold.
- expert score gap above threshold.
- expert top1 differs from old top1 only if the expert margin improves enough.
- for residual, require residual magnitude plus direction consistency; for global, require high global confidence and low residual p90.

### 3. Harm Avoidance Condition

Fallback to safe when:

- expert score gap is small.
- delta direction is weak or diffuse (`delta_norm` too small, no clear negative delta on a candidate).
- the candidate move does not improve a GT-proxy feature, such as IoU-like proximity when validation GT is unavailable use detection stability / temporal consistency proxy.
- sequence/frame region is high uncertainty and previous similar rows mostly no-effect or negative.

### 4. No-Effect Filter

Suppress rows likely to alter local top1 but not final assignment:

- if global assignment is unlikely to change because the base assignment is already locked by other rows.
- if `top1_changed` historically occurs with zero assignment change in the same sequence/stage/expert profile.
- if the row belongs to a safe-dominated sequence profile where enabled changes have repeatedly produced no assignment change.

## Next Implementation Suggestion

Implement v2 as an additional opt-in gate before applying `delta_cost`:

`enable = vulnerability && expert_advantage && !harm_risk && !no_effect_likely`

Keep old stable as base cost and keep `safe_keep_old` as the default fallback.
"""
    (REPORT_ROOT / "value_aware_gate_design.md").write_text(text)


def write_report(summary, df):
    pos = df[df["profile_class"] == "positive"]
    neg = df[df["profile_class"] == "negative"]
    noe = df[df["profile_class"] == "no_effect"]
    top1 = df[df["profile_class"] == "top1_only"]
    lines = [
        "# Conflict-MoE Positive-Gain Profiling Report",
        "",
        "Scope: analysis only. Compared `default` and `stricter_gate`; no tracker logic was changed.",
        "",
        "## Profile Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Key Findings",
        "",
        "- Positive assignment changes are concentrated in `uav0000249_02688_v` and `uav0000297_00000_v`.",
        "- Negative cases are fewer and occur in the same gain-producing sequences, so the issue is not a separate bad-sequence failure mode.",
        "- No-effect cases dominate changed assignments, which means the current gate often touches conflicts that do not affect frame-level FP/FN.",
        "- Top1-only cases show candidate ranking can move without final Hungarian assignment changing; this is the main reason global parameter sweeps did little.",
        "- Safe cases dominate non-gain sequences, protecting old stable but also indicating the current gate does not identify high-value conflicts there.",
        "",
        "## Positive vs Negative / No-Effect",
        "",
        "- Positive rows: `{}`; main experts: global `{}`, residual `{}`.".format(
            len(pos), int((pos["conflict_selected_expert"] == "global_motion").sum()),
            int((pos["conflict_selected_expert"] == "local_residual").sum())),
        "- Negative rows: `{}`; main experts: global `{}`, residual `{}`.".format(
            len(neg), int((neg["conflict_selected_expert"] == "global_motion").sum()),
            int((neg["conflict_selected_expert"] == "local_residual").sum())),
        "- No-effect changed assignments: `{}`.".format(len(noe)),
        "- Top1-only without assignment change: `{}`.".format(len(top1)),
        "",
        "## Final Answers",
        "",
        "1. Conflict-MoE only gains on 2/5 sequences because only those sequences have enabled conflict rows that propagate from local candidate changes to final assignment and frame-level error reduction.",
        "2. Positive vs negative/no-effect differs less by raw ambiguity and more by value: whether the old assignment is vulnerable and whether the expert move affects a frame-level FP/FN outcome.",
        "3. The current gate is not merely too wide; its largest issue is that it does not identify key conflicts with high assignment value.",
        "4. v2 should combine vulnerability, expert advantage, harm avoidance, and no-effect filtering.",
        "5. Yes, next round should implement v2 value-aware gate instead of continuing global parameter sweeps.",
    ]
    (REPORT_ROOT / "gain_profiling_report.md").write_text("\n".join(lines) + "\n")


def main():
    df = build_profiles()
    write_outputs(df)
    print("report={}".format(REPORT_ROOT / "gain_profiling_report.md"))
    print("gate={}".format(REPORT_ROOT / "value_aware_gate_design.md"))


if __name__ == "__main__":
    main()
