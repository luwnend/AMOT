#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401

import torch

from lib.opts import opts
import lib.datasets.dataset.jde as datasets
from lib.tracking_utils.log import logger
from track_AMOT import eval_seq


def main():
    parser = argparse.ArgumentParser(description="Run AMOT/Geo-AMOT on one sequence subset")
    parser.add_argument("--seq", required=True, help="VisDrone sequence name")
    parser.add_argument("--max-frames", type=int, default=30, help="number of frames to run")
    parser.add_argument("--exp-name", default="geo_subset", help="result folder name")
    parser.add_argument("--use-geo-prior", action="store_true", help="enable Geo-AMOT v1")
    parser.add_argument("--geo-cache-dir", default="", help="depth/pose cache root")
    parser.add_argument("--geo-intrinsics-file", default="", help="intrinsics json/txt")
    parser.add_argument("--geo-allow-approx-intrinsics", action="store_true")
    parser.add_argument("--geo-lambda", type=float, default=None)
    parser.add_argument("--geo-min-conf", type=float, default=None)
    parser.add_argument("--geo-max-reproj-dist", type=float, default=None)
    parser.add_argument("--geo-max-scale-change", type=float, default=None)
    parser.add_argument("--geo-use-pose-metadata-quality", action="store_true")
    parser.add_argument("--geo-pose-min-inliers", type=float, default=None)
    parser.add_argument("--geo-pose-min-inlier-ratio", type=float, default=None)
    parser.add_argument("--geo-pose-quality-inliers", type=float, default=None)
    parser.add_argument("--geo-pose-quality-inlier-ratio", type=float, default=None)
    parser.add_argument("--geo-strict-quality-gate", action="store_true")
    parser.add_argument("--geo-hard-min-inliers", type=float, default=None)
    parser.add_argument("--geo-hard-min-inlier-ratio", type=float, default=None)
    parser.add_argument("--geo-hard-min-grid-coverage", type=float, default=None)
    parser.add_argument("--geo-max-kf-center-dist", type=float, default=None)
    parser.add_argument("--geo-max-area-ratio", type=float, default=None)
    parser.add_argument("--geo-adaptive-gate", action="store_true")
    parser.add_argument("--geo-adaptive-min-pose-quality", type=float, default=None)
    parser.add_argument("--geo-adaptive-high-pose-quality", type=float, default=None)
    parser.add_argument("--geo-adaptive-min-lambda", type=float, default=None)
    parser.add_argument("--use-gmc", action="store_true")
    parser.add_argument("--gmc-method", default=None)
    parser.add_argument("--gmc-downscale", type=int, default=None)
    parser.add_argument("--gmc-debug", action="store_true")
    parser.add_argument("--geo-debug", action="store_true")
    parser.add_argument("--association-debug-file", default="")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", default="", help="optional path for a copy of tracker logs")
    args = parser.parse_args()
    logger.setLevel(getattr(logging, args.log_level))
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), mode="w")
        file_handler.setLevel(getattr(logging, args.log_level))
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s]: %(message)s"))
        logger.addHandler(file_handler)

    opt_args = []
    if args.use_geo_prior:
        opt_args.append("--use_geo_prior")
    if args.geo_cache_dir:
        opt_args.extend(["--geo_cache_dir", args.geo_cache_dir])
    if args.geo_intrinsics_file:
        opt_args.extend(["--geo_intrinsics_file", args.geo_intrinsics_file])
    if args.geo_allow_approx_intrinsics:
        opt_args.append("--geo_allow_approx_intrinsics")
    if args.geo_lambda is not None:
        opt_args.extend(["--geo_lambda", str(args.geo_lambda)])
    if args.geo_min_conf is not None:
        opt_args.extend(["--geo_min_conf", str(args.geo_min_conf)])
    if args.geo_max_reproj_dist is not None:
        opt_args.extend(["--geo_max_reproj_dist", str(args.geo_max_reproj_dist)])
    if args.geo_max_scale_change is not None:
        opt_args.extend(["--geo_max_scale_change", str(args.geo_max_scale_change)])
    if args.geo_use_pose_metadata_quality:
        opt_args.append("--geo_use_pose_metadata_quality")
    if args.geo_pose_min_inliers is not None:
        opt_args.extend(["--geo_pose_min_inliers", str(args.geo_pose_min_inliers)])
    if args.geo_pose_min_inlier_ratio is not None:
        opt_args.extend(["--geo_pose_min_inlier_ratio", str(args.geo_pose_min_inlier_ratio)])
    if args.geo_pose_quality_inliers is not None:
        opt_args.extend(["--geo_pose_quality_inliers", str(args.geo_pose_quality_inliers)])
    if args.geo_pose_quality_inlier_ratio is not None:
        opt_args.extend(["--geo_pose_quality_inlier_ratio", str(args.geo_pose_quality_inlier_ratio)])
    if args.geo_strict_quality_gate:
        opt_args.append("--geo_strict_quality_gate")
    if args.geo_hard_min_inliers is not None:
        opt_args.extend(["--geo_hard_min_inliers", str(args.geo_hard_min_inliers)])
    if args.geo_hard_min_inlier_ratio is not None:
        opt_args.extend(["--geo_hard_min_inlier_ratio", str(args.geo_hard_min_inlier_ratio)])
    if args.geo_hard_min_grid_coverage is not None:
        opt_args.extend(["--geo_hard_min_grid_coverage", str(args.geo_hard_min_grid_coverage)])
    if args.geo_max_kf_center_dist is not None:
        opt_args.extend(["--geo_max_kf_center_dist", str(args.geo_max_kf_center_dist)])
    if args.geo_max_area_ratio is not None:
        opt_args.extend(["--geo_max_area_ratio", str(args.geo_max_area_ratio)])
    if args.geo_adaptive_gate:
        opt_args.append("--geo_adaptive_gate")
    if args.geo_adaptive_min_pose_quality is not None:
        opt_args.extend(["--geo_adaptive_min_pose_quality", str(args.geo_adaptive_min_pose_quality)])
    if args.geo_adaptive_high_pose_quality is not None:
        opt_args.extend(["--geo_adaptive_high_pose_quality", str(args.geo_adaptive_high_pose_quality)])
    if args.geo_adaptive_min_lambda is not None:
        opt_args.extend(["--geo_adaptive_min_lambda", str(args.geo_adaptive_min_lambda)])
    if args.use_gmc:
        opt_args.append("--use_gmc")
    if args.gmc_method is not None:
        opt_args.extend(["--gmc_method", args.gmc_method])
    if args.gmc_downscale is not None:
        opt_args.extend(["--gmc_downscale", str(args.gmc_downscale)])
    if args.gmc_debug:
        opt_args.append("--gmc_debug")
    if args.geo_debug:
        opt_args.append("--geo_debug")
    if args.association_debug_file:
        opt_args.extend(["--association_debug_file", args.association_debug_file])

    opt = opts().init(opt_args)
    opt.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    seq_dir = PROJECT_ROOT / "data/VisDrone2019/test_dev/sequences" / args.seq
    files = sorted(seq_dir.glob("*.jpg"))[:args.max_frames]
    if not files:
        raise RuntimeError("No frames found in {}".format(seq_dir))

    data_loader = datasets.LoadImages([str(path) for path in files], opt.img_size)
    result_root = PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / args.exp_name
    result_root.mkdir(parents=True, exist_ok=True)
    result_file = result_root / "{}.txt".format(args.seq)

    frame_count, avg_time, calls = eval_seq(
        opt,
        data_loader,
        "mot",
        str(result_file),
        seq_name=args.seq,
        save_dir=None,
        show_image=False,
        frame_rate=30,
    )
    print("seq={}".format(args.seq))
    print("frames={}".format(frame_count))
    print("device={}".format(opt.device))
    print("use_geo_prior={}".format(opt.use_geo_prior))
    print("geo_cache_dir={}".format(opt.geo_cache_dir))
    print("use_gmc={}".format(getattr(opt, "use_gmc", False)))
    print("result={}".format(result_file))
    if calls > 0:
        print("fps={:.2f}".format(1.0 / max(avg_time, 1e-12)))


if __name__ == "__main__":
    main()
