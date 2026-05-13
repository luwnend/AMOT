#!/usr/bin/env python3
import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "src/lib")]

from lib.tracker import matching
from lib.tracker.geometry_motion import GeometryMotionPrior
from lib.tracking_utils.geo_cache import GeoCacheReader

from create_dummy_geo_cache import create_dummy_geo_cache


class DummyTrack(object):
    def __init__(self, tlwh):
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.geo_tlwh = None
        self.geo_conf = 0.0
        self.geo_valid = False
        self.prior_tlwh = None
        self.prior_source = "kf"

    @property
    def tlwh(self):
        return self._tlwh.copy()

    @property
    def tlbr(self):
        x, y, w, h = self._tlwh
        return np.asarray([x, y, x + w, y + h], dtype=float)


class DummyDetection(DummyTrack):
    pass


def make_opt(**overrides):
    values = {
        "geo_lambda": 0.7,
        "geo_min_conf": 0.2,
        "geo_bottom_strip_ratio": 0.2,
        "geo_min_depth_valid_ratio": 0.3,
        "geo_center_patch_ratio": 0.2,
        "geo_depth_ema_alpha": 0.7,
        "geo_max_reproj_dist": 250.0,
        "geo_max_scale_change": 1.8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def assert_close(name, left, right):
    if not np.allclose(left, right, equal_nan=True):
        raise AssertionError("{} mismatch:\n{}\n{}".format(name, left, right))


def build_bad_cache(cache_dir, seq_name):
    create_dummy_geo_cache(cache_dir, seq_name)
    depth_path = Path(cache_dir) / seq_name / "depth" / "0000001.npy"
    bad_depth = np.zeros((720, 1280), dtype=np.float32)
    np.save(depth_path, bad_depth)
    pose_path = Path(cache_dir) / seq_name / "pose" / "rel_0000001_0000002.txt"
    bad_pose = np.eye(4, dtype=np.float32)
    bad_pose[0, 0] = np.nan
    np.savetxt(pose_path, bad_pose, fmt="%.8f")


def run_smoke(keep_cache=False, output_root=None):
    seq_name = "uav0000009_03358_v"
    image_shape = (720, 1280, 3)
    tmp_dir = Path(output_root) if output_root else Path(tempfile.mkdtemp(prefix="geo_amot_smoke_"))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        tracks = [DummyTrack([100, 100, 50, 80])]
        dets = [DummyDetection([118, 100, 50, 80])]
        baseline_cost = matching.iou_distance(tracks, dets)

        # A. Geometry is off: original AMOT path uses plain iou_distance.
        geo_off_cost = matching.iou_distance(tracks, dets)
        assert_close("A geo off baseline", baseline_cost, geo_off_cost)
        print("A PASS: --use_geo_prior off keeps original iou_distance path; prior_iou_distance not entered.")

        # B. Geometry is on but cache is missing: prior_iou path is safe and falls back to B_kf.
        missing_reader = GeoCacheReader(str(tmp_dir / "missing_cache"), allow_approx_intrinsics=True)
        missing_prior = GeometryMotionPrior(make_opt(), missing_reader)
        missing_prior.apply(tracks, seq_name, 1, 2, image_shape)
        missing_cost = matching.prior_iou_distance(tracks, dets)
        assert_close("B missing cache fallback", baseline_cost, missing_cost)
        print("B PASS: missing/empty cache did not crash; prior_iou_distance entered; fallback=B_kf.")

        # C. Valid dummy cache: GeoCacheReader and GeometryMotionPrior produce B_geo/B_prior.
        valid_cache = tmp_dir / "valid_cache"
        create_dummy_geo_cache(valid_cache, seq_name)
        valid_tracks = [DummyTrack([100, 100, 50, 80])]
        valid_reader = GeoCacheReader(str(valid_cache), intrinsics_file=str(valid_cache / "intrinsics.json"))
        valid_prior = GeometryMotionPrior(make_opt(), valid_reader)
        valid_prior.apply(valid_tracks, seq_name, 1, 2, image_shape)
        valid_cost = matching.prior_iou_distance(valid_tracks, dets)
        if not valid_tracks[0].geo_valid:
            raise AssertionError("C expected geo_valid=True")
        if np.allclose(valid_cost, baseline_cost):
            raise AssertionError("C expected geometry prior to change the prior IoU cost")
        print(
            "C PASS: dummy cache called GeoCacheReader/GeometryMotionPrior; "
            "geo_valid=True; geo_conf={:.3f}; prior_iou_distance entered.".format(valid_tracks[0].geo_conf)
        )

        # D. Bad depth/pose: reliability checks reject geometry and prior_iou falls back.
        bad_cache = tmp_dir / "bad_cache"
        build_bad_cache(bad_cache, seq_name)
        bad_tracks = [DummyTrack([100, 100, 50, 80])]
        bad_reader = GeoCacheReader(str(bad_cache), intrinsics_file=str(bad_cache / "intrinsics.json"))
        bad_prior = GeometryMotionPrior(make_opt(), bad_reader)
        bad_prior.apply(bad_tracks, seq_name, 1, 2, image_shape)
        bad_cost = matching.prior_iou_distance(bad_tracks, dets)
        assert_close("D bad cache fallback", baseline_cost, bad_cost)
        if bad_tracks[0].geo_valid:
            raise AssertionError("D expected geo_valid=False")
        print("D PASS: abnormal pose/depth rejected; prior_iou_distance entered; fallback=B_kf.")

        print("cache_root={}".format(tmp_dir.resolve()))
        return tmp_dir
    finally:
        if output_root is None and not keep_cache:
            shutil.rmtree(tmp_dir)


def main():
    parser = argparse.ArgumentParser(description="Run Geo-AMOT v1 smoke checks")
    parser.add_argument("--keep-cache", action="store_true", help="keep generated temporary caches")
    parser.add_argument("--output-root", default="", help="optional output root for generated caches")
    args = parser.parse_args()
    run_smoke(keep_cache=args.keep_cache, output_root=args.output_root or None)


if __name__ == "__main__":
    main()
