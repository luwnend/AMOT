import json
import os

import numpy as np


class GeoCacheReader(object):
    """Read offline depth, pose, and intrinsics caches for Geo-AMOT.

    Pose convention is fixed to T_prev_to_curr:
        X_curr = T_prev_to_curr @ X_prev

    Depth maps are expected in image pixel coordinates. The tracker never runs a
    depth network internally; missing or malformed cache entries simply return
    invalid packets so the caller can fall back to the original AMOT motion
    prior.
    """

    def __init__(self, cache_dir, intrinsics_file=None, allow_approx_intrinsics=True,
                 use_pose_metadata_quality=False, pose_min_inliers=0,
                 pose_min_inlier_ratio=0.0, pose_quality_inliers=80,
                 pose_quality_inlier_ratio=0.03):
        self.cache_dir = cache_dir
        self.intrinsics_file = intrinsics_file
        self.allow_approx_intrinsics = allow_approx_intrinsics
        self.use_pose_metadata_quality = use_pose_metadata_quality
        self.pose_min_inliers = pose_min_inliers
        self.pose_min_inlier_ratio = pose_min_inlier_ratio
        self.pose_quality_inliers = pose_quality_inliers
        self.pose_quality_inlier_ratio = pose_quality_inlier_ratio
        self._intrinsics = None
        self._intrinsics_by_seq = {}
        self._pose_metadata_by_seq = {}
        self._load_intrinsics()

    @staticmethod
    def frame_key(frame_id):
        return "{:07d}".format(int(frame_id))

    def enabled(self):
        return bool(self.cache_dir)

    def _load_intrinsics(self):
        path = self.intrinsics_file
        if path is None and self.cache_dir:
            candidate = os.path.join(self.cache_dir, "intrinsics.json")
            if os.path.isfile(candidate):
                path = candidate

        if not path or not os.path.isfile(path):
            return

        try:
            if path.lower().endswith(".json"):
                with open(path, "r") as reader:
                    data = json.load(reader)
                if "K" in data:
                    self._intrinsics = np.asarray(data["K"], dtype=float)
                for seq_name, seq_data in data.get("sequences", {}).items():
                    if "K" in seq_data:
                        self._intrinsics_by_seq[seq_name] = np.asarray(seq_data["K"], dtype=float)
            else:
                values = np.loadtxt(path, dtype=float)
                self._intrinsics = values.reshape(3, 3)
        except Exception:
            self._intrinsics = None
            self._intrinsics_by_seq = {}

    def get_intrinsics(self, seq_name, image_shape=None):
        if seq_name in self._intrinsics_by_seq:
            return self._intrinsics_by_seq[seq_name].copy(), 1.0
        if self._intrinsics is not None:
            return self._intrinsics.copy(), 1.0
        if self.allow_approx_intrinsics and image_shape is not None:
            height, width = image_shape[:2]
            focal = float(max(width, height))
            return np.asarray(
                [[focal, 0.0, width * 0.5],
                 [0.0, focal, height * 0.5],
                 [0.0, 0.0, 1.0]],
                dtype=float,
            ), 0.5
        return None, 0.0

    def get_depth(self, seq_name, frame_id):
        if not self.cache_dir:
            return None

        key = self.frame_key(frame_id)
        candidates = [
            os.path.join(self.cache_dir, seq_name, "depth", key + ".npy"),
            os.path.join(self.cache_dir, seq_name, "depth", key + ".npz"),
            os.path.join(self.cache_dir, "depth", seq_name, key + ".npy"),
            os.path.join(self.cache_dir, "depth", seq_name, key + ".npz"),
        ]
        for path in candidates:
            if not os.path.isfile(path):
                continue
            try:
                if path.endswith(".npz"):
                    data = np.load(path)
                    if "depth" in data:
                        return np.asarray(data["depth"], dtype=float)
                    return np.asarray(data[data.files[0]], dtype=float)
                return np.asarray(np.load(path), dtype=float)
            except Exception:
                return None
        return None

    def get_relative_pose(self, seq_name, prev_frame_id, curr_frame_id):
        if not self.cache_dir:
            return None, 0.0

        prev_key = self.frame_key(prev_frame_id)
        curr_key = self.frame_key(curr_frame_id)
        rel_name = "rel_{}_{}".format(prev_key, curr_key)
        candidates = [
            os.path.join(self.cache_dir, seq_name, "pose", rel_name + ".txt"),
            os.path.join(self.cache_dir, seq_name, "pose", rel_name + ".json"),
            os.path.join(self.cache_dir, "pose", seq_name, rel_name + ".txt"),
            os.path.join(self.cache_dir, "pose", seq_name, rel_name + ".json"),
            os.path.join(self.cache_dir, seq_name, "pose", curr_key + ".txt"),
            os.path.join(self.cache_dir, seq_name, "pose", curr_key + ".json"),
        ]
        for path in candidates:
            if not os.path.isfile(path):
                continue
            try:
                if path.endswith(".json"):
                    with open(path, "r") as reader:
                        data = json.load(reader)
                    matrix = data.get("T_prev_to_curr", data.get("T"))
                    quality = float(data.get("quality", 1.0))
                    pose = np.asarray(matrix, dtype=float).reshape(4, 4)
                else:
                    pose = np.loadtxt(path, dtype=float).reshape(4, 4)
                    quality = 1.0
                if np.all(np.isfinite(pose)) and abs(np.linalg.det(pose[:3, :3])) > 1e-8:
                    quality = quality * self._pose_metadata_quality(seq_name, prev_frame_id, curr_frame_id)
                    if quality <= 0.0:
                        return None, 0.0
                    return pose, float(np.clip(quality, 0.0, 1.0))
            except Exception:
                return None, 0.0
        return None, 0.0

    def _load_pose_metadata(self, seq_name):
        if seq_name in self._pose_metadata_by_seq:
            return self._pose_metadata_by_seq[seq_name]
        metadata = {}
        if not self.cache_dir:
            self._pose_metadata_by_seq[seq_name] = metadata
            return metadata
        path = os.path.join(self.cache_dir, seq_name, "pose", "pose_metadata.json")
        if not os.path.isfile(path):
            self._pose_metadata_by_seq[seq_name] = metadata
            return metadata
        try:
            with open(path, "r") as reader:
                data = json.load(reader)
            for pair in data.get("pairs", []):
                key = (str(pair.get("prev_frame")), str(pair.get("curr_frame")))
                metadata[key] = pair
        except Exception:
            metadata = {}
        self._pose_metadata_by_seq[seq_name] = metadata
        return metadata

    def get_pose_metadata(self, seq_name, prev_frame_id, curr_frame_id):
        metadata = self._load_pose_metadata(seq_name)
        key = (self.frame_key(prev_frame_id), self.frame_key(curr_frame_id))
        return metadata.get(key)

    def _pose_metadata_quality(self, seq_name, prev_frame_id, curr_frame_id):
        if not self.use_pose_metadata_quality:
            return 1.0
        metadata = self._load_pose_metadata(seq_name)
        key = (self.frame_key(prev_frame_id), self.frame_key(curr_frame_id))
        pair = metadata.get(key)
        if not pair or not pair.get("success", False):
            return 0.0

        n_inliers = float(pair.get("n_inliers", 0))
        inlier_ratio = float(pair.get("inlier_ratio", 0.0))
        if n_inliers < self.pose_min_inliers:
            return 0.0
        if inlier_ratio < self.pose_min_inlier_ratio:
            return 0.0

        inlier_quality = n_inliers / float(max(self.pose_quality_inliers, 1e-6))
        ratio_quality = inlier_ratio / float(max(self.pose_quality_inlier_ratio, 1e-6))
        return float(np.clip(min(inlier_quality, ratio_quality), 0.0, 1.0))

    def get_frame_packet(self, seq_name, prev_frame_id, curr_frame_id, image_shape=None):
        depth = self.get_depth(seq_name, prev_frame_id)
        pose, pose_quality = self.get_relative_pose(seq_name, prev_frame_id, curr_frame_id)
        pose_metadata = self.get_pose_metadata(seq_name, prev_frame_id, curr_frame_id)
        intrinsics, intrinsic_quality = self.get_intrinsics(seq_name, image_shape)
        valid = depth is not None and pose is not None and intrinsics is not None
        return {
            "valid": valid,
            "depth_prev": depth,
            "T_prev_to_curr": pose,
            "K": intrinsics,
            "pose_quality": pose_quality,
            "pose_metadata": pose_metadata,
            "intrinsic_quality": intrinsic_quality,
        }
