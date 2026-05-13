#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/conflict_moe_value_gate_v21"
LOG_ROOT = REPORT_ROOT / "logs"

SEQS = [
    "uav0000297_00000_v",
    "uav0000119_02301_v",
    "uav0000009_03358_v",
    "uav0000249_02688_v",
    "uav0000188_00000_v",
]


def exp_name(seq):
    return "conflict_valuegate50_v21_{}".format(seq)


def run_seq(seq):
    result_file = (
        PROJECT_ROOT
        / "data/VisDrone2019/test_dev/results"
        / exp_name(seq)
        / "{}.txt".format(seq)
    )
    debug_file = LOG_ROOT / seq / "conflict_assignment_debug.csv"
    if result_file.exists() and debug_file.exists():
        return

    old_cache = PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default" / seq
    cmd = [
        sys.executable,
        "tools/run_flow_moe_amot_subset.py",
        "--seq", seq,
        "--allow-custom-seqs",
        "--max-frames", "50",
        "--exp-name", exp_name(seq),
        "--use-geo-prior",
        "--geo-cache-dir", str(old_cache),
        "--use-conflict-moe",
        "--use-conflict-value-gate-v21",
        "--value21-debug",
        "--flow-moe-debug",
        "--flow-moe-debug-file", str(LOG_ROOT / seq / "flow_moe_debug.csv"),
        "--association-debug-file", str(debug_file),
        "--log-level", "WARNING",
    ]
    stdout_path = LOG_ROOT / seq / "stdout.log"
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
        raise RuntimeError("failed seq={}".format(seq))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_run:
        for seq in SEQS:
            run_seq(seq)
    print("report_root={}".format(REPORT_ROOT))


if __name__ == "__main__":
    main()
