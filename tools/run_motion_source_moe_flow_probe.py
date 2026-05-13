#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import PROJECT_ROOT, SEQ_2, concat_existing, run_tracker


REPORT_ROOT = PROJECT_ROOT / "reports/motion_source_moe_flow_probe"


def exp_name(seq):
    return "motion_source_moe_flow_probe_{}".format(seq)


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    debug_paths = []
    for seq in SEQ_2:
        moe_debug = REPORT_ROOT / "logs" / seq / "motion_moe_probe_debug.csv"
        assoc_debug = REPORT_ROOT / "logs" / seq / "association_debug.csv"
        run_tracker(
            seq,
            exp_name(seq),
            REPORT_ROOT,
            association_debug_file=assoc_debug,
            use_motion_moe=True,
            motion_moe_mode="full",
            motion_moe_debug_file=moe_debug,
            motion_moe_probe_flow=True,
            force=True,
        )
        debug_paths.append(moe_debug)

    debug = concat_existing(debug_paths)
    if debug.empty:
        global_q = pd.DataFrame()
        local_q = pd.DataFrame()
        routing = pd.DataFrame()
    else:
        global_q = debug.groupby(["seq", "frame", "cls_id"]).agg(
            rows=("track_id", "size"),
            global_valid=("global_valid", "max"),
            global_confidence=("global_confidence", "mean"),
            global_inlier_count=("global_inlier_count", "mean"),
            global_inlier_ratio=("global_inlier_ratio", "mean"),
            global_coverage=("global_coverage", "mean"),
            global_reproj_error=("global_reproj_error", "mean"),
            global_motion_magnitude=("global_motion_magnitude", "mean"),
        ).reset_index()
        local_q = debug[[
            "seq", "frame", "cls_id", "track_id", "selected_expert",
            "residual_valid", "residual_magnitude", "direction_consistency",
            "local_valid_points", "local_valid_ratio", "local_confidence",
        ]].copy()
        routing = debug[[
            "seq", "frame", "cls_id", "track_id", "selected_expert", "alpha",
            "expert_confidence", "routing_reason", "global_confidence",
            "local_confidence", "residual_magnitude", "direction_consistency",
            "probe_flow",
        ]].copy()

    global_q.to_csv(REPORT_ROOT / "global_motion_quality.csv", index=False)
    local_q.to_csv(REPORT_ROOT / "local_residual_quality.csv", index=False)
    routing.to_csv(REPORT_ROOT / "expert_routing_dryrun.csv", index=False)

    seq_summary = pd.DataFrame()
    expert_summary = pd.DataFrame()
    if not debug.empty:
        seq_summary = debug.groupby("seq").agg(
            rows=("track_id", "size"),
            global_valid_ratio=("global_valid", "mean"),
            mean_global_conf=("global_confidence", "mean"),
            mean_global_reproj=("global_reproj_error", "mean"),
            mean_global_motion=("global_motion_magnitude", "mean"),
            local_valid_ratio=("residual_valid", "mean"),
            mean_local_conf=("local_confidence", "mean"),
            mean_residual_mag=("residual_magnitude", "mean"),
        ).reset_index()
        expert_summary = debug.groupby(["seq", "selected_expert"]).size().reset_index(name="count")
        expert_summary["ratio"] = expert_summary["count"] / expert_summary.groupby("seq")["count"].transform("sum")

    lines = [
        "# Motion-Source MoE Flow Probe Report",
        "",
        "Probe mode computes global/local flow and dry-run routing, but forces `alpha=0`, so tracking output is not modified by C_MoE.",
        "",
        "## Sequence Quality",
        "",
        seq_summary.to_markdown(index=False) if not seq_summary.empty else "(no rows)",
        "",
        "## Dry-Run Expert Usage",
        "",
        expert_summary.to_markdown(index=False) if not expert_summary.empty else "(no rows)",
        "",
        "## Required Answers",
        "",
        "- Good/bad global quality differs: `{}`".format(_quality_differs(seq_summary)),
        "- Global affine stable enough: `{}`".format(_global_stable(seq_summary)),
        "- Local residual stable enough: `{}`".format(_local_stable(seq_summary)),
        "- Camera-expert inclined frames are listed in `expert_routing_dryrun.csv` where `selected_expert == uav_camera_motion`.",
        "- Local-expert inclined frames are listed in `expert_routing_dryrun.csv` where `selected_expert == local_object_motion`.",
        "- Large flow failure rate: `{}`".format(_large_failure(seq_summary)),
        "- Proceed to full tracking only if failure rate is not large and dry-run routes are not all safe.",
    ]
    (REPORT_ROOT / "flow_probe_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "flow_probe_report.md"))


def _quality_differs(summary):
    if summary.empty or len(summary) < 2:
        return False
    vals = summary.set_index("seq")["mean_global_conf"]
    return bool(vals.max() - vals.min() > 0.05)


def _global_stable(summary):
    if summary.empty:
        return False
    return bool((summary["global_valid_ratio"] > 0.5).all() and (summary["mean_global_conf"] > 0.35).all())


def _local_stable(summary):
    if summary.empty:
        return False
    return bool((summary["local_valid_ratio"] > 0.25).all())


def _large_failure(summary):
    if summary.empty:
        return True
    return bool((summary["global_valid_ratio"] < 0.3).any())


if __name__ == "__main__":
    main()
