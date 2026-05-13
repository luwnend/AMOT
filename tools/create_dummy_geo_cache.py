#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def create_dummy_geo_cache(output_dir, seq_name, width=1280, height=720, depth_value=30.0):
    """Create a minimal Geo-AMOT cache for smoke tests.

    The pose follows the Geo-AMOT contract:
        X_curr = T_prev_to_curr @ X_prev
    """
    output_dir = Path(output_dir)
    depth_dir = output_dir / seq_name / "depth"
    pose_dir = output_dir / seq_name / "pose"
    depth_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = {
        "K": [
            [float(max(width, height)), 0.0, width * 0.5],
            [0.0, float(max(width, height)), height * 0.5],
            [0.0, 0.0, 1.0],
        ]
    }
    (output_dir / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2) + "\n")

    depth = np.full((height, width), depth_value, dtype=np.float32)
    np.save(depth_dir / "0000001.npy", depth)
    np.save(depth_dir / "0000002.npy", depth)

    T_prev_to_curr = np.eye(4, dtype=np.float32)
    T_prev_to_curr[0, 3] = 0.5
    np.savetxt(pose_dir / "rel_0000001_0000002.txt", T_prev_to_curr, fmt="%.8f")


def main():
    parser = argparse.ArgumentParser(description="Create a minimal Geo-AMOT dummy cache")
    parser.add_argument("--output", default="geo_cache_dummy", help="output cache directory")
    parser.add_argument("--seq", default="uav0000009_03358_v", help="sequence name")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--depth", type=float, default=30.0)
    args = parser.parse_args()

    create_dummy_geo_cache(args.output, args.seq, args.width, args.height, args.depth)
    print("created={}".format(Path(args.output).resolve()))
    print("seq={}".format(args.seq))
    print("pose_convention=T_prev_to_curr")


if __name__ == "__main__":
    main()
