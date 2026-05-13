#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_learned_value_data"
LOG_ROOT = REPORT_ROOT / "logs"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]


def result_file(exp_name, seq):
    return PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / exp_name / "{}.txt".format(seq)


def run_cmd(cmd, stdout_path):
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN {}".format(" ".join(cmd)))
    completed = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    stdout_path.write_text(completed.stdout)
    print(completed.stdout[-1200:])
    if completed.returncode != 0:
        raise RuntimeError("failed: {}".format(" ".join(cmd)))


def run_old(seq, frames):
    exp = "learned_value_old_{}f_{}".format(frames, seq)
    debug = LOG_ROOT / "{}f".format(frames) / seq / "old_assignment_debug.csv"
    if result_file(exp, seq).exists() and debug.exists():
        return
    old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
    cmd = [
        sys.executable,
        "tools/run_geo_amot_subset.py",
        "--seq", seq,
        "--max-frames", str(frames),
        "--exp-name", exp,
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache),
        "--geo-allow-approx-intrinsics",
        "--association-debug-file", str(debug),
        "--log-level", "WARNING",
        "--log-file", str(LOG_ROOT / "{}f".format(frames) / seq / "old_stdout_tracker.log"),
    ]
    run_cmd(cmd, LOG_ROOT / "{}f".format(frames) / seq / "old_stdout.log")


def run_conflict(seq, frames):
    exp = "learned_value_conflict_{}f_{}".format(frames, seq)
    debug = LOG_ROOT / "{}f".format(frames) / seq / "conflict_assignment_debug.csv"
    if result_file(exp, seq).exists() and debug.exists():
        return
    old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
    cmd = [
        sys.executable,
        "tools/run_flow_moe_amot_subset.py",
        "--seq", seq,
        "--allow-custom-seqs",
        "--max-frames", str(frames),
        "--exp-name", exp,
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache),
        "--use-conflict-moe",
        "--flow-moe-debug",
        "--flow-moe-debug-file", str(LOG_ROOT / "{}f".format(frames) / seq / "flow_moe_debug.csv"),
        "--association-debug-file", str(debug),
        "--log-level", "WARNING",
    ]
    run_cmd(cmd, LOG_ROOT / "{}f".format(frames) / seq / "conflict_stdout.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_run:
        for seq in SEQS:
            run_old(seq, args.frames)
            run_conflict(seq, args.frames)
    print("report_root={}".format(REPORT_ROOT))


if __name__ == "__main__":
    main()
