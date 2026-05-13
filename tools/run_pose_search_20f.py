#!/usr/bin/env python3
import csv
import json
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQ = "uav0000297_00000_v"
FRAMES = 20
OUT_ROOT = PROJECT_ROOT / "reports/geo_ablation_20f/pose_search"
TABLE_ROOT = PROJECT_ROOT / "reports/geo_ablation_20f/tables"
BASE_CACHE = PROJECT_ROOT / "reports/geo_ablation_20f/cache"
MASK_RESULTS = PROJECT_ROOT / "data/VisDrone2019/test_dev/results/geo_ablate_baseline/uav0000297_00000_v.txt"


CONFIGS = [
    {
        "name": "ratio_nf8000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_clahe_nf8000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": True, "mask": False,
    },
    {
        "name": "mutual_nf8000_fast5_ransac15",
        "matcher": "mutual_ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "crosscheck_nf8000_fast5_ransac15",
        "matcher": "crosscheck", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf4000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 4000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf12000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 12000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast10_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 10,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast20_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 20,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast5_ransac10",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.0, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast5_ransac20",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 2.0, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast5_ratio07",
        "matcher": "ratio", "ratio": 0.7, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "ratio_nf8000_fast5_ratio09",
        "matcher": "ratio", "ratio": 0.9, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": False,
    },
    {
        "name": "mask_ratio_nf8000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": True,
    },
    {
        "name": "mask_ratio_clahe_nf8000_fast5_ransac15",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": True, "mask": True,
    },
    {
        "name": "mask_mutual_nf8000_fast5_ransac15",
        "matcher": "mutual_ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": True,
    },
    {
        "name": "mask_crosscheck_nf8000_fast5_ransac15",
        "matcher": "crosscheck", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 5,
        "ransac_threshold": 1.5, "clahe": False, "mask": True,
    },
    {
        "name": "mask_ratio_nf12000_fast5_ransac20",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 12000, "fast_threshold": 5,
        "ransac_threshold": 2.0, "clahe": False, "mask": True,
    },
    {
        "name": "mask_ratio_nf8000_fast10_ransac20",
        "matcher": "ratio", "ratio": 0.8, "nfeatures": 8000, "fast_threshold": 10,
        "ransac_threshold": 2.0, "clahe": False, "mask": True,
    },
]


def run_config(config):
    cache_root = OUT_ROOT / config["name"]
    cache_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASE_CACHE / "intrinsics.json", cache_root / "intrinsics.json")

    cmd = [
        "python", str(PROJECT_ROOT / "tools/generate_pose_cache_cv2.py"),
        "--seq", SEQ,
        "--frames", str(FRAMES),
        "--cache-root", str(cache_root),
        "--matcher", config["matcher"],
        "--ratio", str(config["ratio"]),
        "--nfeatures", str(config["nfeatures"]),
        "--fast-threshold", str(config["fast_threshold"]),
        "--ransac-threshold", str(config["ransac_threshold"]),
        "--translation-norm", "0.05",
        "--min-inliers", "12",
    ]
    if config["clahe"]:
        cmd.append("--clahe")
    if config["mask"] and MASK_RESULTS.is_file():
        cmd.extend(["--mask-results", str(MASK_RESULTS), "--mask-score-thresh", "0.2", "--mask-dilation", "0.15"])

    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (cache_root / "run.log").write_text(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError("pose config failed: {}\n{}".format(config["name"], completed.stdout))

    metadata_path = cache_root / SEQ / "pose" / "pose_metadata.json"
    with metadata_path.open() as reader:
        metadata = json.load(reader)
    summary = metadata["summary"]
    return {
        "name": config["name"],
        "clahe": config["clahe"],
        "mask": config["mask"] and MASK_RESULTS.is_file(),
        "matcher": config["matcher"],
        "ratio": config["ratio"],
        "nfeatures": config["nfeatures"],
        "fast_threshold": config["fast_threshold"],
        "ransac_threshold": config["ransac_threshold"],
        "total_pairs": summary["total_pairs"],
        "success_pairs": summary["success_pairs"],
        "success_rate": summary["success_rate"],
        "median_inliers": summary["median_inliers"],
        "median_inlier_ratio": summary["median_inlier_ratio"],
        "failure_reasons": json.dumps(summary["failure_reasons"], sort_keys=True),
        "metadata_path": str(metadata_path),
    }


def write_outputs(rows):
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = TABLE_ROOT / "pose_search_20f.csv"
    json_path = TABLE_ROOT / "pose_search_20f.json"
    md_path = TABLE_ROOT / "pose_search_20f.md"

    fields = [
        "name", "clahe", "mask", "matcher", "ratio", "nfeatures", "fast_threshold",
        "ransac_threshold", "total_pairs", "success_pairs", "success_rate",
        "median_inliers", "median_inlier_ratio", "failure_reasons", "metadata_path",
    ]
    with csv_path.open("w", newline="") as writer_file:
        writer = csv.DictWriter(writer_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# Pose Search 20f",
        "",
        "| config | CLAHE | mask | matcher | nfeatures | fast | ransac | success_pairs | success_rate | median_inliers | median_inlier_ratio | failure_reasons |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {name} | {clahe} | {mask} | {matcher} | {nfeatures} | {fast_threshold} | "
            "{ransac_threshold:.1f} | {success_pairs}/{total_pairs} | {success_rate:.4f} | "
            "{median_inliers:.1f} | {median_inlier_ratio:.4f} | `{failure_reasons}` |".format(**row)
        )
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, json_path, md_path


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = [run_config(config) for config in CONFIGS]
    rows.sort(key=lambda row: (row["success_pairs"], row["median_inliers"], row["median_inlier_ratio"]), reverse=True)
    csv_path, json_path, md_path = write_outputs(rows)
    print("csv={}".format(csv_path))
    print("json={}".format(json_path))
    print("markdown={}".format(md_path))
    print("best={}".format(rows[0]["name"]))
    print("best_metadata={}".format(rows[0]["metadata_path"]))


if __name__ == "__main__":
    main()
