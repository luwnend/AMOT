#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def approximate_k(width, height):
    focal = float(max(width, height))
    return [
        [focal, 0.0, width * 0.5],
        [0.0, focal, height * 0.5],
        [0.0, 0.0, 1.0],
    ]


def infer_depth(model, processor, image_path, device, output_size):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        depth = outputs.predicted_depth
        depth = F.interpolate(
            depth.unsqueeze(1),
            size=output_size,
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    depth = depth.detach().cpu().numpy().astype(np.float32)
    depth[~np.isfinite(depth)] = 0.0
    depth = np.maximum(depth, 0.0)
    return depth


def main():
    parser = argparse.ArgumentParser(
        description="Generate Geo-AMOT depth cache with local Depth Anything V2 fallback"
    )
    parser.add_argument("--seq", default="uav0000297_00000_v")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--temporal-ema", type=float, default=0.25,
                        help="EMA weight for current frame; 1 disables smoothing")
    parser.add_argument("--no-intrinsics", action="store_true")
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

    if not args.no_intrinsics:
        intrinsics = {
            "K": approximate_k(width, height),
            "note": "Approximate intrinsics: focal=max(width,height), principal point=image center.",
            "pose_convention": "T_prev_to_curr, X_curr = T_prev_to_curr @ X_prev",
        }
        (output / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2) + "\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(args.model_id, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(args.model_id, local_files_only=True).to(device)
    model.eval()

    ema = None
    alpha = float(np.clip(args.temporal_ema, 0.0, 1.0))
    stats = []
    for idx, frame_path in enumerate(frame_paths, start=1):
        depth = infer_depth(model, processor, frame_path, device, (height, width))
        if ema is None or alpha >= 1.0:
            ema = depth
        else:
            ema = alpha * depth + (1.0 - alpha) * ema
        output_depth = ema.astype(np.float32)
        key = "{:07d}".format(idx)
        np.save(depth_dir / "{}.npy".format(key), output_depth)

        valid = output_depth[np.isfinite(output_depth) & (output_depth > 0)]
        stats.append({
            "frame": key,
            "min": float(valid.min()) if valid.size else 0.0,
            "median": float(np.median(valid)) if valid.size else 0.0,
            "max": float(valid.max()) if valid.size else 0.0,
        })
        print("saved_depth={} median={:.4f}".format(depth_dir / "{}.npy".format(key), stats[-1]["median"]))

    metadata = {
        "seq": args.seq,
        "frames": len(frame_paths),
        "image_size": [width, height],
        "depth_source": "Depth Anything V2 Small HF local cache",
        "primary_depth_plan": "Video Depth Anything was requested but unavailable in current environment",
        "temporal_smoothing": {
            "method": "EMA over per-frame Depth Anything V2 outputs",
            "alpha_current": alpha,
        },
        "intrinsics": "approximate K written unless --no-intrinsics is used",
        "stats": stats,
    }
    (output / "depth_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("cache={}".format(output))
    print("seq={}".format(args.seq))
    print("frames={}".format(len(frame_paths)))
    print("device={}".format(device))
    print("depth_dir={}".format(depth_dir))


if __name__ == "__main__":
    main()
