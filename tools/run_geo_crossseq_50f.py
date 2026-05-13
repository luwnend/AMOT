#!/usr/bin/env python3
import argparse
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/geo_crossseq_50f"
SEQ_NAMES = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]


def run(cmd, log_path=None):
    print("RUN {}".format(" ".join(str(item) for item in cmd)))
    completed = subprocess.run(
        [str(item) for item in cmd],
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(completed.stdout)
    print(completed.stdout[-2000:])
    if completed.returncode != 0:
        raise RuntimeError("command failed: {}".format(" ".join(str(item) for item in cmd)))


def prepare_cache(seq, include_new_conservative=False):
    new_cache = REPORT_ROOT / "cache" / "new" / seq
    old_cache = REPORT_ROOT / "cache" / "old_rebuilt_default" / seq
    new_cache.mkdir(parents=True, exist_ok=True)
    old_cache.mkdir(parents=True, exist_ok=True)

    depth_meta = new_cache / "depth_metadata.json"
    if not depth_meta.is_file():
        run([
            "/home/pc1/anaconda3/bin/conda", "run", "-n", "DUMOT",
            "python", "tools/generate_depth_anything_v2_cache.py",
            "--seq", seq,
            "--frames", "50",
            "--output", new_cache,
            "--temporal-ema", "0.25",
        ], REPORT_ROOT / "logs" / seq / "depth_generation.log")

    old_depth = old_cache / seq / "depth"
    if old_depth.exists():
        shutil.rmtree(old_depth)
    old_depth.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(new_cache / seq / "depth", old_depth)
    shutil.copy2(new_cache / "intrinsics.json", old_cache / "intrinsics.json")

    new_pose_meta = new_cache / seq / "pose" / "pose_metadata.json"
    if include_new_conservative and not new_pose_meta.is_file():
        run([
            "python", "tools/generate_pose_cache_cv2.py",
            "--seq", seq,
            "--frames", "50",
            "--cache-root", new_cache,
            "--matcher", "ratio",
            "--ratio", "0.8",
            "--nfeatures", "8000",
            "--fast-threshold", "20",
            "--ransac-threshold", "1.5",
            "--translation-norm", "0.05",
            "--min-inliers", "12",
        ], REPORT_ROOT / "logs" / seq / "pose_new_config.log")

    old_pose_meta = old_cache / seq / "pose" / "pose_metadata.json"
    if not old_pose_meta.is_file():
        run([
            "python", "tools/generate_pose_cache_cv2.py",
            "--seq", seq,
            "--frames", "50",
            "--cache-root", old_cache,
        ], REPORT_ROOT / "logs" / seq / "pose_old_default.log")

    return new_cache, old_cache


def run_tracker(seq, run_name, extra_args):
    log_file = REPORT_ROOT / "logs" / seq / "{}.log".format(run_name)
    exp_name = "geo_cross50_{}_{}".format(run_name, seq)
    cmd = [
        "/home/pc1/anaconda3/bin/conda", "run", "-n", "DAMOT",
        "python", "tools/run_geo_amot_subset.py",
        "--seq", seq,
        "--max-frames", "50",
        "--exp-name", exp_name,
        "--log-file", log_file,
    ] + list(extra_args)
    run(cmd, REPORT_ROOT / "logs" / seq / "{}_stdout.log".format(run_name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-new-conservative", action="store_true")
    args = parser.parse_args()

    (REPORT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    for seq in SEQ_NAMES:
        print("=== {} ===".format(seq))
        new_cache, old_cache = prepare_cache(seq, include_new_conservative=args.include_new_conservative)
        run_tracker(seq, "baseline", [])
        run_tracker(seq, "geo_off", [])
        run_tracker(seq, "old_rebuilt_default", [
            "--use-geo-prior",
            "--geo-cache-dir", old_cache,
            "--geo-debug",
        ])
        if args.include_new_conservative:
            run_tracker(seq, "new_conservative", [
                "--use-geo-prior",
                "--geo-cache-dir", new_cache,
                "--geo-use-pose-metadata-quality",
                "--geo-pose-min-inliers", "50",
                "--geo-pose-min-inlier-ratio", "0.008",
                "--geo-pose-quality-inliers", "100",
                "--geo-pose-quality-inlier-ratio", "0.02",
                "--geo-max-reproj-dist", "120",
                "--geo-max-scale-change", "1.2",
                "--geo-lambda", "0.35",
                "--geo-min-conf", "0.1",
                "--geo-debug",
            ])


if __name__ == "__main__":
    main()
