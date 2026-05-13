#!/usr/bin/env python3
import math
from pathlib import Path

import numpy as np
import pandas as pd

from conflict_refiner_common import (
    DATA_ROOT, PROJECT_ROOT, eval_row, result_file, run_tracker,
)


REPORT_ROOT = PROJECT_ROOT / "reports/motion_source_moe_v11_diagnosis"
SEQ = "uav0000249_02688_v"


def exp_name(run):
    return "motion_source_moe_v11_diag_{}_{}".format(run, SEQ)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = REPORT_ROOT / "logs" / SEQ
    old_assoc = log_dir / "old_rebuilt_default_association_debug.csv"
    cur_assoc = log_dir / "motion_moe_current_association_debug.csv"
    cur_moe = log_dir / "motion_moe_current_motion_moe_debug.csv"

    run_tracker(
        SEQ, exp_name("old_rebuilt_default"), REPORT_ROOT,
        association_debug_file=old_assoc,
        force=True,
    )
    run_tracker(
        SEQ, exp_name("motion_moe_current"), REPORT_ROOT,
        association_debug_file=cur_assoc,
        use_motion_moe=True,
        motion_moe_mode="full",
        motion_moe_debug_file=cur_moe,
        extra_flags=["--motion-moe-v11-debug"],
        force=True,
    )

    metrics = pd.DataFrame([
        eval_row(SEQ, "old_rebuilt_default", exp_name("old_rebuilt_default")),
        eval_row(SEQ, "motion_moe_current", exp_name("motion_moe_current")),
    ])
    metrics.to_csv(REPORT_ROOT / "metrics_current.csv", index=False)

    attribution = build_attribution(old_assoc, cur_assoc, cur_moe, SEQ)
    attribution.to_csv(REPORT_ROOT / "assignment_change_attribution.csv", index=False)
    negative = attribution[attribution["effect_sign"] == "negative"].copy()
    negative.to_csv(REPORT_ROOT / "negative_change_cases.csv", index=False)
    summary = summarize_errors(attribution)
    summary.to_csv(REPORT_ROOT / "expert_error_summary.csv", index=False)
    write_report(metrics, attribution, summary)
    print("report={}".format(REPORT_ROOT / "v11_diagnosis_report.md"))


def build_attribution(old_assoc_path, cur_assoc_path, cur_moe_path, seq):
    old = pd.read_csv(old_assoc_path)
    cur = pd.read_csv(cur_assoc_path)
    moe = pd.read_csv(cur_moe_path) if Path(cur_moe_path).exists() else pd.DataFrame()
    key = ["seq", "frame", "cls_id", "stage", "track_id"]
    old_cols = key + [
        "matched", "assigned_det_index", "assigned_det_row", "assigned_det_score",
        "assigned_det_tlwh", "final_top1_det", "final_top_gap",
    ]
    cur_cols = key + [
        "matched", "assigned_det_index", "assigned_det_row", "assigned_det_score",
        "assigned_det_tlwh", "final_top1_det", "final_top_gap",
    ]
    merged = pd.merge(old[old_cols], cur[cur_cols], on=key, suffixes=("_old", "_new"))
    changed = merged[
        (merged["matched_old"] != merged["matched_new"]) |
        (merged["assigned_det_index_old"] != merged["assigned_det_index_new"])
    ].copy()
    if not moe.empty:
        moe_cols = [
            "seq", "frame", "cls_id", "stage", "track_id", "selected_expert",
            "alpha", "raw_alpha", "effective_alpha", "expert_confidence",
            "routing_reason", "C_IOU_top1_det", "C_MoE_top1_det",
            "C_uni_old_top1_det", "C_uni_moe_top1_det", "C_App_top1_det",
            "expert_top1_det", "expert_top1_det_score", "expert_top1_det_area",
            "track_area", "top1_changed", "C_uni_top1_changed",
            "top1_top2_gap_before", "top1_top2_gap_after", "C_uni_gap_before",
            "C_uni_gap_after", "global_confidence", "global_inlier_ratio",
            "global_reproj_error", "local_confidence", "residual_magnitude",
            "direction_consistency", "local_valid_points", "agreement_gate",
            "agreement_gate_pass", "agreement_gate_reason", "uncertain_amot",
            "expert_agrees_uni_topk", "expert_agrees_app_topk", "row_delta_norm",
            "row_delta_min", "row_delta_max",
        ]
        present = [col for col in moe_cols if col in moe.columns]
        changed = pd.merge(changed, moe[present], on=key, how="left")

    gt = load_gt(seq)
    rows = []
    for _, row in changed.iterrows():
        old_box = parse_box(row.get("assigned_det_tlwh_old", ""))
        new_box = parse_box(row.get("assigned_det_tlwh_new", ""))
        old_gt, old_iou = best_gt(gt, int(row["frame"]), old_box)
        new_gt, new_iou = best_gt(gt, int(row["frame"]), new_box)
        effect = classify_effect(
            int(row.get("matched_old", 0)),
            int(row.get("matched_new", 0)),
            old_gt,
            new_gt,
        )
        item = row.to_dict()
        item.update({
            "old_best_gt_id": old_gt,
            "old_best_gt_iou": old_iou,
            "new_best_gt_id": new_gt,
            "new_best_gt_iou": new_iou,
            "assignment_effect": effect,
            "effect_sign": effect_sign(effect),
            "detection_score": float(row.get("assigned_det_score_new", 0.0) or 0.0),
            "bbox_area": box_area(new_box),
            "old_assigned_det_index": int(row.get("assigned_det_index_old", -1)),
            "new_assigned_det_index": int(row.get("assigned_det_index_new", -1)),
            "old_C_uni_top1_det": int(row.get("final_top1_det_old", -1)),
            "new_C_uni_top1_det": int(row.get("final_top1_det_new", -1)),
            "old_C_uni_gap": float(row.get("final_top_gap_old", 0.0) or 0.0),
            "new_C_uni_gap": float(row.get("final_top_gap_new", 0.0) or 0.0),
        })
        rows.append(item)
    return pd.DataFrame(rows)


def load_gt(seq):
    path = DATA_ROOT / "annotations" / "{}.txt".format(seq)
    cols = ["frame", "id", "x", "y", "w", "h", "score", "class", "trunc", "occ"]
    df = pd.read_csv(path, header=None, names=cols)
    return {int(fid): group[["id", "x", "y", "w", "h"]].to_dict("records")
            for fid, group in df.groupby("frame")}


def parse_box(text):
    if text is None or (isinstance(text, float) and math.isnan(text)) or str(text).strip() == "":
        return None
    vals = [float(item) for item in str(text).split("|")[:4]]
    if len(vals) != 4:
        return None
    return vals


def box_area(box):
    if box is None:
        return 0.0
    return float(max(0.0, box[2]) * max(0.0, box[3]))


def best_gt(gt, frame, box):
    if box is None:
        return -1, 0.0
    best_id = -1
    best_iou = 0.0
    for obj in gt.get(frame, []):
        iou = tlwh_iou(box, [obj["x"], obj["y"], obj["w"], obj["h"]])
        if iou > best_iou:
            best_iou = iou
            best_id = int(obj["id"])
    if best_iou < 0.5:
        return -1, float(best_iou)
    return best_id, float(best_iou)


def tlwh_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(aw, 0.0) * max(ah, 0.0) + max(bw, 0.0) * max(bh, 0.0) - inter
    return inter / union if union > 0 else 0.0


def classify_effect(old_matched, new_matched, old_gt, new_gt):
    old_ok = old_matched and old_gt >= 0
    new_ok = new_matched and new_gt >= 0
    if not old_matched and new_matched:
        return "FN_decrease" if new_ok else "FP_increase"
    if old_matched and not new_matched:
        return "negative" if old_ok else "positive"
    if old_ok and not new_ok:
        return "FP_increase"
    if not old_ok and new_ok:
        return "FN_decrease"
    if old_ok and new_ok and old_gt != new_gt:
        return "ID_change"
    return "no_effect"


def effect_sign(effect):
    if effect in ("FP_increase", "ID_change", "negative"):
        return "negative"
    if effect in ("FN_decrease", "positive"):
        return "positive"
    return "no_effect"


def summarize_errors(df):
    columns = [
        "selected_expert", "changes", "negative_changes", "fp_increase",
        "id_change", "positive_changes", "no_effect", "mean_alpha",
        "mean_raw_alpha", "mean_det_score", "mean_track_area",
        "low_score_changes", "small_target_changes", "low_gap_changes",
        "high_alpha_changes", "no_uni_agreement", "no_app_agreement",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for expert, group in df.groupby("selected_expert", dropna=False):
        effects = group["assignment_effect"].value_counts()
        rows.append({
            "selected_expert": expert,
            "changes": int(len(group)),
            "negative_changes": int((group["effect_sign"] == "negative").sum()),
            "fp_increase": int(effects.get("FP_increase", 0)),
            "id_change": int(effects.get("ID_change", 0)),
            "positive_changes": int((group["effect_sign"] == "positive").sum()),
            "no_effect": int((group["effect_sign"] == "no_effect").sum()),
            "mean_alpha": mean_col(group, "alpha"),
            "mean_raw_alpha": mean_col(group, "raw_alpha"),
            "mean_det_score": mean_col(group, "detection_score"),
            "mean_track_area": mean_col(group, "track_area"),
            "low_score_changes": int((pd.to_numeric(group.get("detection_score", 0), errors="coerce").fillna(0) < 0.5).sum()),
            "small_target_changes": int((pd.to_numeric(group.get("track_area", 0), errors="coerce").fillna(0) < 256).sum()),
            "low_gap_changes": int((pd.to_numeric(group.get("C_uni_gap_before", 0), errors="coerce").fillna(0) <= 0.05).sum()),
            "high_alpha_changes": int((pd.to_numeric(group.get("alpha", 0), errors="coerce").fillna(0) > 0.25).sum()),
            "no_uni_agreement": int((pd.to_numeric(group.get("expert_agrees_uni_topk", 1), errors="coerce").fillna(1) == 0).sum()),
            "no_app_agreement": int((pd.to_numeric(group.get("expert_agrees_app_topk", 1), errors="coerce").fillna(1) == 0).sum()),
        })
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["negative_changes", "changes"], ascending=False)


def mean_col(df, col):
    if col not in df.columns:
        return 0.0
    values = pd.to_numeric(df[col], errors="coerce")
    return float(values.mean()) if values.notna().any() else 0.0


def write_report(metrics, attribution, summary):
    old = metrics[metrics["run"] == "old_rebuilt_default"].iloc[0]
    cur = metrics[metrics["run"] == "motion_moe_current"].iloc[0]
    effects = attribution["assignment_effect"].value_counts() if not attribution.empty else pd.Series(dtype=int)
    lines = [
        "# Motion-Source MoE v1.1 Diagnosis",
        "",
        "Scope: `{}`, first 50 frames, current `motion_moe_full` attribution.".format(SEQ),
        "",
        "## Metric Delta",
        "",
        "- MOTA: `{:.6f}` -> `{:.6f}` (`{:+.6f}`)".format(old["mota"], cur["mota"], cur["mota"] - old["mota"]),
        "- IDF1: `{:.6f}` -> `{:.6f}` (`{:+.6f}`)".format(old["idf1"], cur["idf1"], cur["idf1"] - old["idf1"]),
        "- FP: `{:.0f}` -> `{:.0f}` (`{:+.0f}`)".format(old["num_false_positives"], cur["num_false_positives"], cur["num_false_positives"] - old["num_false_positives"]),
        "- IDS: `{:.0f}` -> `{:.0f}` (`{:+.0f}`)".format(old["num_switches"], cur["num_switches"], cur["num_switches"] - old["num_switches"]),
        "",
        "## Assignment Change Effects",
        "",
        effects.reset_index(name="count").rename(columns={"index": "assignment_effect"}).to_markdown(index=False),
        "",
        "## Expert Error Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Required Diagnosis",
        "",
        "- Total assignment changes: `{}`.".format(len(attribution)),
        "- Negative changes: `{}`.".format(int((attribution.get("effect_sign", "") == "negative").sum()) if not attribution.empty else 0),
        "- FP-increase cases: `{}`.".format(int((attribution.get("assignment_effect", "") == "FP_increase").sum()) if not attribution.empty else 0),
        "- High-alpha changed rows (`alpha > 0.25`): `{}`.".format(int((pd.to_numeric(attribution.get("alpha", 0), errors="coerce").fillna(0) > 0.25).sum()) if not attribution.empty else 0),
        "- Missing C_uni top-k agreement: `{}`.".format(int((pd.to_numeric(attribution.get("expert_agrees_uni_topk", 1), errors="coerce").fillna(1) == 0).sum()) if not attribution.empty else 0),
        "- Missing C_App top-k agreement: `{}`.".format(int((pd.to_numeric(attribution.get("expert_agrees_app_topk", 1), errors="coerce").fillna(1) == 0).sum()) if not attribution.empty else 0),
    ]
    (REPORT_ROOT / "v11_diagnosis_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
