#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_v21"
PROFILE_ROOT = PROJECT_ROOT / "reports/conflict_moe_gain_profiling_50f"
VALUE_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_50f"

KEY = ["seq", "frame", "cls_id", "stage", "track_id"]


def load_profiles():
    pos = pd.read_csv(PROFILE_ROOT / "positive_gain_profile.csv")
    neg = pd.read_csv(PROFILE_ROOT / "negative_gain_profile.csv")
    no_effect = pd.read_csv(PROFILE_ROOT / "no_effect_profile.csv")
    top1 = pd.read_csv(PROFILE_ROOT / "top1_only_profile.csv")
    pos = pos[pos["config"] == "default"].copy()
    neg = neg[neg["config"] == "default"].copy()
    no_effect = no_effect[no_effect["config"] == "default"].copy()
    top1 = top1[top1["config"] == "default"].copy()
    return pos, neg, no_effect, top1


def merge_decisions(profile):
    decision = pd.read_csv(VALUE_ROOT / "value_gate_decision_breakdown.csv", low_memory=False)
    cols = KEY + [
        "conflict_selected_expert", "value_original_expert",
        "value_vulnerability_pass", "value_expert_advantage_pass",
        "value_harm_avoidance_pass", "value_no_effect_filter_pass",
        "value_final_enabled", "value_safe_reason", "conflict_base_gap",
        "conflict_competing_tracks", "conflict_close_count", "conflict_expert_conf",
        "top1_top2_gap", "conflict_delta_norm", "value_expert_margin_gain",
        "value_delta_clear", "final_changed_top1",
    ]
    merged = pd.merge(profile, decision[cols], on=KEY, how="left", suffixes=("_default", "_v2"))
    merged["v2_kept"] = merged["value_final_enabled"].fillna(0).astype(int)
    merged["v2_filter_reason"] = merged["value_safe_reason"].fillna("missing in v2 debug")
    return merged


def condition_matrix(df, label):
    rows = []
    for col in [
        "value_vulnerability_pass",
        "value_expert_advantage_pass",
        "value_harm_avoidance_pass",
        "value_no_effect_filter_pass",
    ]:
        vals = df[col].fillna(0).astype(int) if col in df.columns else pd.Series(dtype=int)
        rows.append({
            "profile": label,
            "condition": col,
            "pass": int((vals == 1).sum()),
            "fail": int((vals == 0).sum()),
            "fail_ratio": float((vals == 0).mean()) if len(vals) else 0.0,
        })
    reasons = df["v2_filter_reason"].fillna("").value_counts().reset_index()
    reasons.columns = ["condition", "fail"]
    reasons["profile"] = label + "_safe_reason"
    reasons["pass"] = 0
    reasons["fail_ratio"] = reasons["fail"] / max(len(df), 1)
    return pd.concat([pd.DataFrame(rows), reasons[["profile", "condition", "pass", "fail", "fail_ratio"]]], ignore_index=True)


def numeric_summary(name, df):
    cols = [
        "conflict_ambiguity_score", "conflict_base_gap", "conflict_competing_tracks",
        "conflict_expert_conf", "top1_top2_gap_default", "conflict_delta_norm_default",
        "residual_magnitude", "direction_consistency", "value_expert_margin_gain",
    ]
    rows = []
    for col in cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        rows.append({
            "group": name,
            "feature": col,
            "count": len(vals),
            "mean": float(vals.mean()),
            "median": float(vals.median()),
            "p25": float(vals.quantile(0.25)),
            "p75": float(vals.quantile(0.75)),
        })
    return rows


def write_report(pos, kept_pos, filtered_pos, filtered_neg, no_effect, top1, matrix, summaries):
    reason_counts = filtered_pos["v2_filter_reason"].value_counts().reset_index()
    reason_counts.columns = ["reason", "filtered_positive_rows"]
    neg_reason = filtered_neg["v2_filter_reason"].value_counts().reset_index()
    neg_reason.columns = ["reason", "filtered_negative_rows"]
    lines = [
        "# Value Gate v2 False-Negative Analysis",
        "",
        "Scope: analysis only. This report compares default positive assignment changes with v2 gate decisions.",
        "",
        "## Positive Recall",
        "",
        "- Default positive cases: `{}`".format(len(pos)),
        "- Kept by v2: `{}`".format(len(kept_pos)),
        "- Filtered by v2: `{}`".format(len(filtered_pos)),
        "",
        "## Filtered Positive Reasons",
        "",
        reason_counts.to_markdown(index=False) if len(reason_counts) else "No filtered positives.",
        "",
        "## Filtered Negative Reasons",
        "",
        neg_reason.to_markdown(index=False) if len(neg_reason) else "No filtered negatives.",
        "",
        "## Condition Failure Matrix",
        "",
        matrix.to_markdown(index=False),
        "",
        "## Feature Summary",
        "",
        summaries.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "1. v2 false negatives are mostly caused by hard thresholds on delta norm, residual magnitude/direction, and no-leverage checks.",
        "2. Kept positives tend to pass all four gates, but filtered positives can still have high residual magnitude or useful assignment changes despite weak delta norm.",
        "3. Negative/top1-only filtering is useful when the row is non-ambiguous, motion confidence is low, or correction direction is weak.",
        "4. Over-filtering comes from treating marginal value signals as hard rejects. v2.1 should keep only safety-critical rejects hard and convert the rest into alpha scaling.",
    ]
    (REPORT_ROOT / "v2_false_negative_analysis.md").write_text("\n".join(lines) + "\n")


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    pos, neg, no_effect, top1 = load_profiles()
    pos_v2 = merge_decisions(pos)
    neg_v2 = merge_decisions(neg)
    no_effect_v2 = merge_decisions(no_effect)
    top1_v2 = merge_decisions(top1)

    kept_pos = pos_v2[pos_v2["v2_kept"] > 0].copy()
    filtered_pos = pos_v2[pos_v2["v2_kept"] == 0].copy()
    filtered_neg = neg_v2[neg_v2["v2_kept"] == 0].copy()

    matrices = [
        condition_matrix(pos_v2, "default_positive"),
        condition_matrix(kept_pos, "kept_positive"),
        condition_matrix(filtered_pos, "filtered_positive"),
        condition_matrix(neg_v2, "default_negative"),
        condition_matrix(no_effect_v2, "default_no_effect"),
        condition_matrix(top1_v2, "default_top1_only"),
    ]
    matrix = pd.concat(matrices, ignore_index=True)
    summary_rows = []
    for name, part in [
        ("kept_positive", kept_pos),
        ("filtered_positive", filtered_pos),
        ("filtered_negative", filtered_neg),
        ("no_effect", no_effect_v2),
        ("top1_only", top1_v2),
    ]:
        summary_rows.extend(numeric_summary(name, part))
    summaries = pd.DataFrame(summary_rows)

    filtered_pos.to_csv(REPORT_ROOT / "filtered_positive_cases.csv", index=False)
    kept_pos.to_csv(REPORT_ROOT / "kept_positive_cases.csv", index=False)
    filtered_neg.to_csv(REPORT_ROOT / "filtered_negative_cases.csv", index=False)
    matrix.to_csv(REPORT_ROOT / "condition_failure_matrix.csv", index=False)
    write_report(pos_v2, kept_pos, filtered_pos, filtered_neg, no_effect_v2, top1_v2, matrix, summaries)
    print("report={}".format(REPORT_ROOT / "v2_false_negative_analysis.md"))


if __name__ == "__main__":
    main()
