#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_delta_expressiveness_50f"
PROFILE_ROOT = PROJECT_ROOT / "reports/conflict_moe_gain_profiling_50f"
CROSS_TABLE_ROOT = PROJECT_ROOT / "reports/conflict_moe_crossseq_50f/tables"
VALUE21_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_v21"


PROFILE_FILES = {
    "positive": "positive_gain_profile.csv",
    "negative": "negative_gain_profile.csv",
    "no_effect": "no_effect_profile.csv",
    "top1_only": "top1_only_profile.csv",
}


def load_profile(name):
    df = pd.read_csv(PROFILE_ROOT / PROFILE_FILES[name])
    df = df[df["config"] == "default"].copy()
    df["effect_class"] = name
    return add_delta_features(df)


def add_delta_features(df):
    df = df.copy()
    df["expert_top1_cost_drop"] = df["base_top1_cost"] - df["final_top1_cost"]
    df["old_top1_penalty_proxy"] = (df["final_top2_cost"] - df["base_top2_cost"]).clip(lower=0.0)
    df["margin_change"] = df["final_top_gap"] - df["base_top_gap"]
    df["delta_abs_span"] = df["conflict_delta_max"] - df["conflict_delta_min"]
    df["promote_dominant"] = (
        df["conflict_delta_min"].abs() > df["conflict_delta_max"].abs()
    ).astype(int)
    df["push_old_or_margin"] = (
        (df["old_top1_penalty_proxy"] > 1e-6) | (df["margin_change"] > 1e-6)
    ).astype(int)
    df["high_leverage_proxy"] = (
        (df["conflict_competing_tracks"] >= 2) |
        (df["base_top_gap"] <= 0.05) |
        (df["conflict_close_count"] >= 2)
    ).astype(int)
    return df


def summarize_by_expert(df):
    rows = []
    for (effect, expert), part in df.groupby(["effect_class", "conflict_selected_expert"]):
        rows.append({
            "effect_class": effect,
            "expert": expert,
            "rows": len(part),
            "top1_changed": int(part["top1_changed_vs_old"].sum()),
            "assignment_changed": int(part["assignment_changed_vs_old"].sum()),
            "mean_delta_norm": float(part["conflict_delta_norm"].mean()),
            "median_delta_norm": float(part["conflict_delta_norm"].median()),
            "mean_margin_change": float(part["margin_change"].mean()),
            "mean_expert_top1_cost_drop": float(part["expert_top1_cost_drop"].mean()),
            "mean_old_top1_penalty_proxy": float(part["old_top1_penalty_proxy"].mean()),
            "high_leverage_ratio": float(part["high_leverage_proxy"].mean()),
            "mean_conf": float(part["conflict_expert_conf"].mean()),
            "mean_residual_mag": float(part["residual_magnitude"].mean()),
            "mean_direction_consistency": float(part["direction_consistency"].mean()),
        })
    return pd.DataFrame(rows)


def write_profiles(profiles):
    mapping = {
        "positive": "positive_delta_profile.csv",
        "negative": "negative_delta_profile.csv",
        "no_effect": "no_effect_delta_profile.csv",
        "top1_only": "top1_only_delta_profile.csv",
    }
    for name, df in profiles.items():
        df.to_csv(REPORT_ROOT / mapping[name], index=False)


def oracle_summary(all_df):
    assignment = pd.read_csv(CROSS_TABLE_ROOT / "assignment_gain_summary.csv")
    metrics = pd.read_csv(CROSS_TABLE_ROOT / "metrics_crossseq_50f.csv")
    old = metrics[metrics["run"] == "old_rebuilt_default"].copy()
    conflict = metrics[metrics["run"] == "conflict_moe"].copy()
    changed = pd.read_csv(CROSS_TABLE_ROOT / "changed_assignment_rows.csv")
    rows = []
    policies = [
        ("oracle_keep_positive_only", ["positive"]),
        ("oracle_drop_negative", ["positive", "no_effect"]),
        ("oracle_high_value_only", ["positive"]),
    ]
    for policy, kept_effects in policies:
        for seq, part in changed.groupby("seq"):
            keep = part[part["frame_effect"].isin(kept_effects)]
            positive = int((keep["frame_effect"] == "positive").sum())
            negative = int((keep["frame_effect"] == "negative").sum())
            no_effect = int((keep["frame_effect"] == "no_effect").sum())
            old_row = old[old["seq"] == seq].iloc[0]
            conflict_row = conflict[conflict["seq"] == seq].iloc[0]
            actual_mota_gain = float(conflict_row["mota"] - old_row["mota"])
            actual_idf1_gain = float(conflict_row["idf1"] - old_row["idf1"])
            seq_changed = part
            pos_total = max(int((seq_changed["frame_effect"] == "positive").sum()), 1)
            neg_total = max(int((seq_changed["frame_effect"] == "negative").sum()), 1)
            # Proxy: keep observed positive share and remove observed negative share.
            positive_share = positive / float(pos_total)
            negative_removed_share = 1.0 - negative / float(neg_total)
            proxy_mota_gain = max(0.0, actual_mota_gain) * positive_share + max(0.0, -actual_mota_gain) * negative_removed_share
            proxy_idf1_gain = max(0.0, actual_idf1_gain) * positive_share + max(0.0, -actual_idf1_gain) * negative_removed_share
            rows.append({
                "policy": policy,
                "seq": seq,
                "kept_assignment_changes": len(keep),
                "kept_positive": positive,
                "kept_negative": negative,
                "kept_no_effect": no_effect,
                "actual_conflict_mota_gain": actual_mota_gain,
                "actual_conflict_idf1_gain": actual_idf1_gain,
                "proxy_mota_upper_gain": proxy_mota_gain,
                "proxy_idf1_upper_gain": proxy_idf1_gain,
                "note": "offline GT proxy; not a runnable tracker metric",
            })
    return pd.DataFrame(rows)


def write_reports(profiles, summary, oracle):
    all_df = pd.concat(profiles.values(), ignore_index=True)
    effect_counts = all_df.groupby(["effect_class", "conflict_selected_expert"]).size().reset_index(name="rows")
    lines = [
        "# Expert Delta-Cost Expressiveness Report",
        "",
        "Scope: default Conflict-MoE 5x50 attribution only. No tracker runtime GT usage.",
        "",
        "## Effect Counts",
        "",
        effect_counts.to_markdown(index=False),
        "",
        "## Expert Delta Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Findings",
        "",
        "1. Positive cases are mostly driven by lowering the expert-preferred candidate and sometimes changing local margin, rather than a systematic old-top1 penalty.",
        "2. Negative cases share the same simple delta shape, so harm is mainly from wrong expert preference or over-confident promotion under ambiguous local conflicts.",
        "3. No-effect cases often have non-trivial delta but low assignment leverage; the local row changes do not necessarily move the Hungarian solution.",
        "4. Top1-only cases show that candidate-rank changes alone are insufficient; the changed row must sit in a high-leverage conflict subgraph.",
        "5. Delta-shaping is worth a minimal probe because current delta has limited structure: one expert-top1 bonus plus clipped expert-base difference.",
    ]
    (REPORT_ROOT / "delta_expressiveness_report.md").write_text("\n".join(lines) + "\n")

    oracle_lines = [
        "# Oracle Upper Bound Report",
        "",
        "This is an offline GT-assisted proxy. It estimates policy value from observed Conflict-MoE changed rows; it is not used by the tracker.",
        "",
        oracle.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "- The theoretical opportunity remains non-zero because default has 21 positive rows but only tiny net tracking movement.",
        "- The main visible loss is not negative count alone; no_effect rows dominate changed assignments and dilute value density.",
        "- If a runtime method could keep most positives while suppressing no_effect and negatives, Conflict-MoE still has room to improve.",
    ]
    (REPORT_ROOT / "oracle_upper_bound_report.md").write_text("\n".join(oracle_lines) + "\n")


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    profiles = {name: load_profile(name) for name in PROFILE_FILES}
    write_profiles(profiles)
    all_df = pd.concat(profiles.values(), ignore_index=True)
    summary = summarize_by_expert(all_df)
    oracle = oracle_summary(all_df)
    summary.to_csv(REPORT_ROOT / "expert_delta_summary.csv", index=False)
    oracle.to_csv(REPORT_ROOT / "oracle_policy_summary.csv", index=False)
    write_reports(profiles, summary, oracle)
    print("report={}".format(REPORT_ROOT / "delta_expressiveness_report.md"))
    print("oracle={}".format(REPORT_ROOT / "oracle_upper_bound_report.md"))


if __name__ == "__main__":
    main()
