#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQ_NAMES = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]


def scale_intrinsics(src, dst, scale):
    with src.open() as reader:
        data = json.load(reader)
    if "K" in data:
        data["K"][0][0] = float(data["K"][0][0]) * scale
        data["K"][1][1] = float(data["K"][1][1]) * scale
    for seq_data in data.get("sequences", {}).values():
        if "K" in seq_data:
            seq_data["K"][0][0] = float(seq_data["K"][0][0]) * scale
            seq_data["K"][1][1] = float(seq_data["K"][1][1]) * scale
    data["k_scale"] = scale
    data["note"] = "Focal fx/fy scaled for K sensitivity; principal point unchanged."
    dst.write_text(json.dumps(data, indent=2) + "\n")


def run(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--report-root", default="reports/geo_k_sensitivity_50f")
    args = parser.parse_args()

    report_root = PROJECT_ROOT / args.report_root
    scale_tag = "k{:.1f}".format(args.scale).replace(".", "p")
    for seq in SEQ_NAMES:
        stable = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
        out = report_root / "cache" / scale_tag / seq
        seq_out = out / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        scale_intrinsics(stable / "intrinsics.json", out / "intrinsics.json", args.scale)
        depth_src = stable / seq / "depth"
        depth_dst = seq_out / "depth"
        if depth_dst.exists():
            shutil.rmtree(depth_dst)
        shutil.copytree(depth_src, depth_dst)
        cmd = [
            "python", "tools/generate_pose_cache_cv2.py",
            "--seq", seq,
            "--frames", "50",
            "--cache-root", str(out),
            "--matcher", "ratio",
            "--ratio", "0.8",
            "--nfeatures", "8000",
            "--fast-threshold", "5",
            "--ransac-threshold", "1.5",
            "--translation-norm", "0.05",
            "--min-inliers", "12",
        ]
        run(cmd, report_root / "logs" / scale_tag / "{}_pose.log".format(seq))
        print("{} {}".format(scale_tag, seq))


if __name__ == "__main__":
    main()
