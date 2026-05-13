#!/usr/bin/env python3
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/pose_failure_waterfall_50f"
TABLE_ROOT = REPORT_ROOT / "tables"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]

CONFIGS = [
    {
        "name": "stable_old_rebuilt_default",
        "path": PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default/{seq}/{seq}/pose/pose_metadata.json",
    },
    {
        "name": "frontup_strict_pose",
        "path": PROJECT_ROOT / "reports/geo_frontend_upgrade_50f/cache_upgraded/{seq}/{seq}/pose/pose_metadata.json",
    },
]


def pct(numer, denom):
    return float(numer) / float(denom) if denom else 0.0


def ratio(pair):
    good = float(pair.get("n_good_matches", 0) or 0)
    if good <= 0:
        return 0.0
    return float(pair.get("n_inliers", 0) or 0) / good


def load_metadata(config, seq):
    path = Path(str(config["path"]).format(seq=seq))
    with path.open() as reader:
        data = json.load(reader)
    return path, data


def analyze_one(config, seq):
    path, data = load_metadata(config, seq)
    params = data.get("parameters", {})
    pairs = data.get("pairs", [])
    min_keypoints = float(params.get("min_keypoints", 32))
    min_good_matches = float(params.get("min_good_matches", 24))
    min_inliers = float(params.get("min_inliers", 0))
    min_inlier_ratio = float(params.get("min_inlier_ratio", 0))
    min_grid_coverage = float(params.get("min_grid_coverage", 0))

    counts = Counter()
    fail_reasons = Counter()
    first_failed_stage = Counter()
    totals = {
        "n_keypoints_prev": [],
        "n_keypoints_curr": [],
        "n_good_matches": [],
        "n_displacement_filtered": [],
        "n_inliers": [],
        "inlier_ratio": [],
        "grid_coverage_prev": [],
        "grid_coverage_curr": [],
    }

    for pair in pairs:
        counts["total_pairs"] += 1
        reason = pair.get("failure_reason") or "success"
        fail_reasons[reason] += 1

        n_kp_prev = float(pair.get("n_keypoints_prev", 0) or 0)
        n_kp_curr = float(pair.get("n_keypoints_curr", 0) or 0)
        n_good = float(pair.get("n_good_matches", 0) or 0)
        n_inliers = float(pair.get("n_inliers", 0) or 0)
        inlier_ratio = ratio(pair)
        grid_prev = float(pair.get("grid_coverage_prev", 1.0) or 0.0)
        grid_curr = float(pair.get("grid_coverage_curr", 1.0) or 0.0)

        totals["n_keypoints_prev"].append(n_kp_prev)
        totals["n_keypoints_curr"].append(n_kp_curr)
        totals["n_good_matches"].append(n_good)
        totals["n_displacement_filtered"].append(float(pair.get("n_displacement_filtered", 0) or 0))
        totals["n_inliers"].append(n_inliers)
        totals["inlier_ratio"].append(inlier_ratio)
        totals["grid_coverage_prev"].append(grid_prev)
        totals["grid_coverage_curr"].append(grid_curr)

        if n_kp_prev >= min_keypoints and n_kp_curr >= min_keypoints:
            counts["keypoints_ok"] += 1
        else:
            first_failed_stage["keypoints"] += 1
            continue

        if n_good >= min_good_matches:
            counts["matches_ok"] += 1
        else:
            first_failed_stage["matches"] += 1
            continue

        if n_inliers > 0:
            counts["pose_estimated"] += 1
        else:
            first_failed_stage["essential_or_recover_pose"] += 1
            continue

        if n_inliers >= min_inliers:
            counts["inliers_ok"] += 1
        else:
            first_failed_stage["inliers"] += 1
            continue

        if inlier_ratio >= min_inlier_ratio:
            counts["inlier_ratio_ok"] += 1
        else:
            first_failed_stage["inlier_ratio"] += 1
            continue

        if min_grid_coverage <= 0 or (grid_prev >= min_grid_coverage and grid_curr >= min_grid_coverage):
            counts["grid_coverage_ok"] += 1
        else:
            first_failed_stage["grid_coverage"] += 1
            continue

        if pair.get("success", False):
            counts["success"] += 1
        else:
            first_failed_stage[reason] += 1

    total = counts["total_pairs"]
    def med(values):
        values = sorted(values)
        if not values:
            return 0.0
        mid = len(values) // 2
        if len(values) % 2:
            return float(values[mid])
        return float((values[mid - 1] + values[mid]) * 0.5)

    row = {
        "seq": seq,
        "pose_config": config["name"],
        "metadata_path": str(path),
        "total_pairs": total,
        "keypoints_ok": counts["keypoints_ok"],
        "matches_ok": counts["matches_ok"],
        "pose_estimated": counts["pose_estimated"],
        "inliers_ok": counts["inliers_ok"],
        "inlier_ratio_ok": counts["inlier_ratio_ok"],
        "grid_coverage_ok": counts["grid_coverage_ok"],
        "success_pairs": counts["success"],
        "success_rate": pct(counts["success"], total),
        "median_good_matches": med(totals["n_good_matches"]),
        "median_displacement_filtered": med(totals["n_displacement_filtered"]),
        "median_inliers": med(totals["n_inliers"]),
        "median_inlier_ratio": med(totals["inlier_ratio"]),
        "median_grid_coverage_prev": med(totals["grid_coverage_prev"]),
        "median_grid_coverage_curr": med(totals["grid_coverage_curr"]),
        "failure_reasons": json.dumps(dict(fail_reasons), sort_keys=True),
        "first_failed_stage": json.dumps(dict(first_failed_stage), sort_keys=True),
        "min_keypoints": min_keypoints,
        "min_good_matches": min_good_matches,
        "min_inliers": min_inliers,
        "min_inlier_ratio": min_inlier_ratio,
        "min_grid_coverage": min_grid_coverage,
        "mask_border_ratio": float(params.get("mask_border_ratio", 0) or 0),
        "displacement_mad_scale": float(params.get("displacement_mad_scale", 0) or 0),
    }
    return row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows):
    by_seq = defaultdict(dict)
    for row in rows:
        by_seq[row["seq"]][row["pose_config"]] = row

    lines = [
        "# Pose Failure Waterfall 50f",
        "",
        "Scope: compare current stable pose cache against the more aggressive frontup pose cache on the same 5 sequences x 50 frames. This diagnoses frontend/gate failure without changing tracker association.",
        "",
        "| seq | config | success | keypoints | matches | pose_est | inliers | ratio | grid | median good | median filtered | median inliers | median ratio | first failed stage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for seq in SEQS:
        for config in [item["name"] for item in CONFIGS]:
            row = by_seq[seq][config]
            total = float(row["total_pairs"])
            lines.append(
                "| {seq} | {cfg} | {succ}/{total} ({sr:.2%}) | {kp:.2%} | {m:.2%} | {pe:.2%} | {io:.2%} | {ir:.2%} | {g:.2%} | {mg:.1f} | {mf:.1f} | {mi:.1f} | {mir:.4f} | `{ffs}` |".format(
                    seq=seq,
                    cfg=config,
                    succ=row["success_pairs"],
                    total=row["total_pairs"],
                    sr=row["success_rate"],
                    kp=row["keypoints_ok"] / total,
                    m=row["matches_ok"] / total,
                    pe=row["pose_estimated"] / total,
                    io=row["inliers_ok"] / total,
                    ir=row["inlier_ratio_ok"] / total,
                    g=row["grid_coverage_ok"] / total,
                    mg=row["median_good_matches"],
                    mf=row["median_displacement_filtered"],
                    mi=row["median_inliers"],
                    mir=row["median_inlier_ratio"],
                    ffs=row["first_failed_stage"],
                )
            )

    lines.extend([
        "",
        "## Diagnosis",
        "",
        "- Stable pose fails mainly at `inliers`: keypoints and ratio matches usually pass, then recoverPose/final inlier count rejects many pairs.",
        "- Frontup pose collapses on `uav0000188_00000_v` and degrades coverage on `uav0000119_02301_v`; the added displacement filter, higher fast threshold, border mask, and grid coverage do not improve cross-seq success.",
        "- The main actionable issue is not detector/tracker coverage. It is pose frontend robustness: match filtering and pose quality gates are too sequence-sensitive.",
        "",
        "## Artifacts",
        "",
        "- Waterfall CSV: `{}`".format(TABLE_ROOT / "pose_failure_waterfall_50f.csv"),
        "- Waterfall JSON: `{}`".format(TABLE_ROOT / "pose_failure_waterfall_50f.json"),
    ])
    report_path = REPORT_ROOT / "pose_failure_waterfall_50f_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def main():
    rows = []
    for seq in SEQS:
        for config in CONFIGS:
            rows.append(analyze_one(config, seq))
    write_csv(TABLE_ROOT / "pose_failure_waterfall_50f.csv", rows)
    (TABLE_ROOT / "pose_failure_waterfall_50f.json").write_text(json.dumps(rows, indent=2) + "\n")
    report = write_report(rows)
    print("report={}".format(report))
    print("csv={}".format(TABLE_ROOT / "pose_failure_waterfall_50f.csv"))


if __name__ == "__main__":
    main()
