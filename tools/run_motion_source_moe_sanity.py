#!/usr/bin/env python3
import pandas as pd

from conflict_refiner_common import (
    PROJECT_ROOT, RESULT_ROOT, SEQ_2, diff_files, read_csv_or_empty,
    result_file, run_tracker,
)
from lib.tracking_utils.motion_source_moe import MotionSourceMoE


REPORT_ROOT = PROJECT_ROOT / "reports/motion_source_moe_sanity"


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    debug_paths = []
    for seq in SEQ_2:
        reference = RESULT_ROOT / "geo_cross50_old_rebuilt_default_{}".format(seq) / "{}.txt".format(seq)
        configs = [
            ("motion_moe_off", "motion_source_moe_sanity_off_{}".format(seq), None),
            ("motion_moe_safe_only", "motion_source_moe_sanity_safe_only_{}".format(seq), "safe_only"),
            ("motion_moe_kf_only", "motion_source_moe_sanity_kf_only_{}".format(seq), "kf_only"),
        ]
        for run, exp, mode in configs:
            assoc_debug = REPORT_ROOT / "logs" / seq / "{}_association_debug.csv".format(run)
            moe_debug = REPORT_ROOT / "logs" / seq / "{}_motion_moe_debug.csv".format(run)
            kwargs = {"association_debug_file": assoc_debug, "force": True}
            if mode is not None:
                kwargs.update({
                    "use_motion_moe": True,
                    "motion_moe_mode": mode,
                    "motion_moe_debug_file": moe_debug,
                })
                debug_paths.append(moe_debug)
            run_tracker(seq, exp, REPORT_ROOT, **kwargs)
            row = {"seq": seq, "run": run}
            row.update(diff_files(reference, result_file(exp, seq)))
            rows.append(row)

    diff = pd.DataFrame(rows)
    diff.to_csv(REPORT_ROOT / "diff_check.csv", index=False)
    samples = []
    for path in debug_paths:
        df = read_csv_or_empty(path)
        if not df.empty:
            samples.append(df.head(80))
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(REPORT_ROOT / "debug_sample.csv", index=False)
    else:
        pd.DataFrame(columns=MotionSourceMoE.FIELDNAMES).to_csv(REPORT_ROOT / "debug_sample.csv", index=False)

    off_ok = bool((diff[diff["run"] == "motion_moe_off"]["exact_match"] == 1).all())
    safe_ok = bool((diff[diff["run"] == "motion_moe_safe_only"]["exact_match"] == 1).all())
    kf_ok = bool((diff[diff["run"] == "motion_moe_kf_only"]["exact_match"] == 1).all())
    lines = [
        "# Motion-Source MoE Sanity Report",
        "",
        "Scope: two representative sequences, first 50 frames.",
        "",
        "## Variable Mapping",
        "",
        "- `C_AMC`: `dist_off = matching.reid_motion(...)`.",
        "- `C_IOU`: first-association motion IoU branch before AMC multiplication; in the current old-stable runs this is `prior_iou_cost` when `--use-geo-prior` is enabled, otherwise `base_iou_cost`.",
        "- `C_App`: `dists = matching.embedding_distance(...)`.",
        "- `C_uni`: `matching.fuse_score_three(C_AMC * C_IOU, C_App, detections)`; Motion-Source MoE replaces only `C_IOU` with `C_MoE` before this fusion.",
        "",
        "## Diff Check",
        "",
        diff.to_markdown(index=False),
        "",
        "## Result",
        "",
        "- MoE off equals old_rebuilt_default: `{}`".format(off_ok),
        "- `safe_only` equals old_rebuilt_default: `{}`".format(safe_ok),
        "- `kf_only` equals old_rebuilt_default: `{}`".format(kf_ok),
        "- Overall sanity pass: `{}`".format(bool(off_ok and safe_ok and kf_ok)),
    ]
    (REPORT_ROOT / "sanity_report.md").write_text("\n".join(lines) + "\n")
    print("report={}".format(REPORT_ROOT / "sanity_report.md"))


if __name__ == "__main__":
    main()
