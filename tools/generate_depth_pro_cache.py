#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPTH_PRO_ROOT = Path("/home/pc1/SelfTrEncMOT/ml-depth-pro")
if (DEPTH_PRO_ROOT / "src").is_dir():
    sys.path.insert(0, str(DEPTH_PRO_ROOT / "src"))

import depth_pro  # noqa: E402


def frame_key(frame_id):
    return "{:07d}".format(int(frame_id))


def valid_stats(depth):
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if valid.size == 0:
        return {
            "valid_ratio": 0.0,
            "min": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "max": 0.0,
        }
    return {
        "valid_ratio": float(valid.size) / float(depth.size),
        "min": float(np.min(valid)),
        "median": float(np.median(valid)),
        "mean": float(np.mean(valid)),
        "max": float(np.max(valid)),
    }


def resize_depth(depth, size_hw):
    height, width = size_hw
    tensor = torch.from_numpy(depth).float().view(1, 1, depth.shape[0], depth.shape[1])
    tensor = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return tensor.squeeze().numpy().astype(np.float32)


def infer_depth(model, transform, image_path, device):
    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image)
    with torch.no_grad():
        prediction = model.infer(image, f_px=f_px)
    depth = prediction["depth"].detach().cpu().numpy().astype(np.float32)
    depth[~np.isfinite(depth)] = 0.0
    depth = np.maximum(depth, 0.0)
    focal = prediction.get("focallength_px")
    if focal is not None and hasattr(focal, "detach"):
        focal = float(focal.detach().cpu().item())
    return depth, focal


def main():
    parser = argparse.ArgumentParser(description="Generate Geo-AMOT depth cache using local Depth Pro")
    parser.add_argument("--seq", required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--output", required=True, help="cache root containing <seq>/depth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=str(DEPTH_PRO_ROOT / "checkpoints/depth_pro.pt"))
    parser.add_argument("--temporal-ema", type=float, default=1.0,
                        help="EMA weight for current frame; 1 disables smoothing")
    args = parser.parse_args()

    seq_dir = PROJECT_ROOT / "data/VisDrone2019/test_dev/sequences" / args.seq
    frame_paths = sorted(seq_dir.glob("*.jpg"))[:args.frames]
    if not frame_paths:
        raise RuntimeError("No frames found in {}".format(seq_dir))

    sample = cv2.imread(str(frame_paths[0]))
    if sample is None:
        raise RuntimeError("Failed to read {}".format(frame_paths[0]))
    height, width = sample.shape[:2]

    output = Path(args.output)
    depth_dir = output / args.seq / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    old_cwd = os.getcwd()
    os.chdir(str(Path(args.checkpoint).resolve().parent.parent))
    try:
        model, transform = depth_pro.create_model_and_transforms(device=device)
    finally:
        os.chdir(old_cwd)
    model.eval()

    alpha = float(np.clip(args.temporal_ema, 0.0, 1.0))
    ema = None
    stats = []
    started = time.time()
    for idx, frame_path in enumerate(frame_paths, start=1):
        frame_started = time.time()
        depth, focal_px = infer_depth(model, transform, str(frame_path), device)
        if depth.shape != (height, width):
            depth = resize_depth(depth, (height, width))
        if ema is None or alpha >= 1.0:
            ema = depth
        else:
            ema = alpha * depth + (1.0 - alpha) * ema
        output_depth = ema.astype(np.float32)
        key = frame_key(idx)
        np.save(depth_dir / "{}.npy".format(key), output_depth)
        row = {
            "frame": key,
            "shape": [int(output_depth.shape[0]), int(output_depth.shape[1])],
            "focallength_px": focal_px,
            "seconds": time.time() - frame_started,
        }
        row.update(valid_stats(output_depth))
        stats.append(row)
        print("saved_depth={} median={:.4f} valid={:.4f} sec={:.2f}".format(
            depth_dir / "{}.npy".format(key),
            row["median"],
            row["valid_ratio"],
            row["seconds"],
        ))

    metadata = {
        "seq": args.seq,
        "frames": len(frame_paths),
        "image_size": [int(width), int(height)],
        "depth_source": "Depth Pro local checkpoint",
        "depth_pro_root": str(DEPTH_PRO_ROOT),
        "checkpoint": args.checkpoint,
        "device": str(device),
        "video_temporal_consistency": False,
        "temporal_smoothing": {
            "method": "none" if alpha >= 1.0 else "EMA over per-frame Depth Pro outputs",
            "alpha_current": alpha,
        },
        "cache_contract": "<cache_root>/<seq>/depth/<frame>.npy",
        "elapsed_seconds": time.time() - started,
        "summary": {
            "depth_files": len(stats),
            "median_depth_median": float(np.median([row["median"] for row in stats])) if stats else 0.0,
            "median_valid_ratio": float(np.median([row["valid_ratio"] for row in stats])) if stats else 0.0,
            "shape": [int(height), int(width)],
        },
        "stats": stats,
    }
    metadata_path = output / "depth_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("cache={}".format(output))
    print("metadata={}".format(metadata_path))
    print("depth_dir={}".format(depth_dir))
    print("frames={}".format(len(stats)))


if __name__ == "__main__":
    main()
