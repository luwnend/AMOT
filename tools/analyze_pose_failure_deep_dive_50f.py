#!/usr/bin/env python3
import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/pose_failure_deep_dive_50f"
TABLE_ROOT = REPORT_ROOT / "tables"

REPRESENTATIVE = [
    ("good", "uav0000249_02688_v"),
    ("bad", "uav0000188_00000_v"),
]
STABLE_CACHE = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default"
K_TABLE = PROJECT_ROOT / "reports/geo_k_sensitivity_50f/tables/pose_k_sensitivity_50f.csv"
WATERFALL_TABLE = PROJECT_ROOT / "reports/pose_failure_waterfall_50f/tables/pose_failure_waterfall_50f.csv"


def median(values):
    values = sorted(float(v) for v in values)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) * 0.5


def pct(value):
    return "{:.2f}%".format(100.0 * float(value))


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_pairs(label, seq):
    metadata_path = STABLE_CACHE / seq / seq / "pose/pose_metadata.json"
    with metadata_path.open() as reader:
        metadata = json.load(reader)
    pairs = metadata["pairs"]
    params = metadata["parameters"]
    failures = Counter()
    success = 0
    recover_ok = 0
    raw = {
        "good_matches": [],
        "inliers": [],
        "inlier_ratio": [],
        "raw_translation_norm": [],
    }
    worst = []
    for pair in pairs:
        good = float(pair.get("n_good_matches", 0) or 0)
        inliers = float(pair.get("n_inliers", 0) or 0)
        ratio = float(pair.get("inlier_ratio", 0) or (inliers / good if good else 0.0))
        raw["good_matches"].append(good)
        raw["inliers"].append(inliers)
        raw["inlier_ratio"].append(ratio)
        if pair.get("raw_translation_norm") is not None:
            raw["raw_translation_norm"].append(float(pair["raw_translation_norm"]))
        if pair.get("success"):
            success += 1
        else:
            failures[pair.get("failure_reason") or "unknown"] += 1
        if inliers > 0:
            recover_ok += 1
        worst.append((inliers, ratio, pair["prev_frame"], pair["curr_frame"], pair.get("failure_reason") or "success", good))
    worst = sorted(worst)[:8]
    total = len(pairs)
    return {
        "label": label,
        "seq": seq,
        "metadata_path": str(metadata_path),
        "total_pairs": total,
        "success_pairs": success,
        "success_rate": success / float(total) if total else 0.0,
        "recover_or_essential_nonzero_inlier_pairs": recover_ok,
        "recover_or_essential_nonzero_inlier_rate": recover_ok / float(total) if total else 0.0,
        "final_inlier_fail_pairs": max(recover_ok - success, 0),
        "median_good_matches": median(raw["good_matches"]),
        "median_inliers": median(raw["inliers"]),
        "median_inlier_ratio": median(raw["inlier_ratio"]),
        "median_raw_translation_norm": median(raw["raw_translation_norm"]),
        "min_inliers": float(params.get("min_inliers", 0) or 0),
        "failure_reasons": json.dumps(dict(failures), sort_keys=True),
        "worst_pairs": json.dumps([
            {
                "prev": prev,
                "curr": curr,
                "inliers": inliers,
                "inlier_ratio": ratio,
                "good_matches": good,
                "reason": reason,
            }
            for inliers, ratio, prev, curr, reason, good in worst
        ]),
    }


def k_rows_for(seq):
    return [row for row in read_csv(K_TABLE) if row["seq"] == seq]


def waterfall_rows_for(seq):
    return [
        row for row in read_csv(WATERFALL_TABLE)
        if row["seq"] == seq and row["pose_config"] == "stable_old_rebuilt_default"
    ]


def write_report(rows):
    by_label = {row["label"]: row for row in rows}
    good = by_label["good"]
    bad = by_label["bad"]

    lines = [
        "# Pose Failure Deep Dive 50f",
        "",
        "Scope: two representative sequences selected from the stable 5x50 probe. `uav0000249_02688_v` is the good case because stable pose succeeds on all 49 pairs and gives the clearest Geo-AMOT gain. `uav0000188_00000_v` is the bad case because keypoints/matches remain abundant but final pose success collapses to 19/49.",
        "",
        "## Step Attribution",
        "",
        "| label | seq | success | recover/essential nonzero inliers | final inlier fail | median good matches | median inliers | median inlier ratio | failure reasons |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {seq} | {succ}/{total} ({sr}) | {recover}/{total} ({rr}) | {final_fail} | {good:.1f} | {inliers:.1f} | {ratio:.4f} | `{fail}` |".format(
                label=row["label"],
                seq=row["seq"],
                succ=row["success_pairs"],
                total=row["total_pairs"],
                sr=pct(row["success_rate"]),
                recover=row["recover_or_essential_nonzero_inlier_pairs"],
                rr=pct(row["recover_or_essential_nonzero_inlier_rate"]),
                final_fail=row["final_inlier_fail_pairs"],
                good=row["median_good_matches"],
                inliers=row["median_inliers"],
                ratio=row["median_inlier_ratio"],
                fail=row["failure_reasons"],
            )
        )

    lines.extend([
        "",
        "## K Sensitivity On Representatives",
        "",
        "| seq | focal scale | success | median inliers | median ratio | failure reasons |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for _, seq in REPRESENTATIVE:
        for row in k_rows_for(seq):
            lines.append(
                "| {} | {} | {}/{} ({}) | {:.1f} | {:.4f} | `{}` |".format(
                    seq,
                    row["focal_scale"],
                    row["success_pairs"],
                    row["total_pairs"],
                    pct(row["success_rate"]),
                    float(row["median_inliers"]),
                    float(row["median_inlier_ratio"]),
                    row["failure_reasons"],
                )
            )

    lines.extend([
        "",
        "## Failure Mode Judgment",
        "",
        "- Matching count is not the primary bottleneck in the bad sequence: median good matches are `{:.1f}`, comparable or higher than the good sequence's `{:.1f}`.".format(
            bad["median_good_matches"], good["median_good_matches"]
        ),
        "- The collapse happens after matching, at essential/recoverPose and final inlier count: bad sequence has only `{}` successful pairs and median inliers `{:.1f}`, while good sequence has `{}` successful pairs and median inliers `{:.1f}`.".format(
            bad["success_pairs"], bad["median_inliers"], good["success_pairs"], good["median_inliers"]
        ),
        "- Point distribution is not proven as the main cause from current stable metadata: all keypoint/match gates pass, and the existing metadata does not store spatial bin histograms for stable cache. Frontup's grid gate did not rescue the bad sequence in the prior waterfall, so distribution alone is unlikely to explain the collapse.",
        "- Approximate K contributes but is not the dominant single cause: focal scale 0.8/1.0/1.2 leaves the good sequence at 100% and keeps the bad sequence around 37-39% success. Small focal changes do not repair the final inlier failure.",
        "- Most likely failure mode: motion/scene geometry plus dynamic foreground contamination produce many descriptor matches that are not mutually consistent under one essential matrix. This appears as recoverPose/final-inlier collapse rather than a raw feature-count failure.",
        "",
        "## Practical Implication",
        "",
        "- Do not keep tightening strict gate as the only lever. Low-quality pose should fallback; medium-quality pose should receive low geo weight; only high-quality pose should strongly affect association.",
        "- A future pose-front upgrade should log spatial bins/foreground overlap and motion magnitude per pair so that point distribution vs motion degeneracy can be separated cleanly.",
        "",
        "Artifacts: `{}` and `{}`.".format(
            TABLE_ROOT / "pose_failure_deep_dive_50f.csv",
            TABLE_ROOT / "representative_worst_pairs_50f.json",
        ),
    ])
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    path = REPORT_ROOT / "pose_failure_deep_dive_50f_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    rows = [summarize_pairs(label, seq) for label, seq in REPRESENTATIVE]
    write_csv(TABLE_ROOT / "pose_failure_deep_dive_50f.csv", rows)
    worst = {row["seq"]: json.loads(row["worst_pairs"]) for row in rows}
    (TABLE_ROOT / "representative_worst_pairs_50f.json").write_text(json.dumps(worst, indent=2) + "\n")
    report = write_report(rows)
    print("report={}".format(report))


if __name__ == "__main__":
    main()
