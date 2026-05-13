import numpy as np

from lib.tracking_utils.motion_moe_types import RoutingDecision


class MotionSourceRouter(object):
    """Rule-based top-1 router for Motion-Source MoE."""

    def __init__(self, opt=None):
        self.mode = str(getattr(opt, "motion_moe_mode", "full"))
        self.routing = str(getattr(opt, "motion_moe_routing", "top1"))
        self.base_alpha = float(getattr(opt, "motion_moe_base_alpha", 0.5))
        self.alpha_max = float(getattr(opt, "motion_moe_alpha_max", 0.7))
        self.global_min_conf = float(getattr(opt, "motion_moe_global_min_conf", 0.45))
        self.global_min_inlier_ratio = float(getattr(opt, "motion_moe_global_min_inlier_ratio", 0.35))
        self.global_min_coverage = float(getattr(opt, "motion_moe_global_min_coverage", 0.20))
        self.global_max_reproj_error = float(getattr(opt, "motion_moe_global_max_reproj_error", 4.0))
        self.global_min_motion = float(getattr(opt, "motion_moe_global_min_motion", 1.0))
        self.local_min_conf = float(getattr(opt, "motion_moe_local_min_conf", 0.45))
        self.local_min_points = int(getattr(opt, "motion_moe_local_min_points", 6))
        self.local_min_direction = float(getattr(opt, "motion_moe_local_min_direction_consistency", 0.45))
        self.local_min_residual = float(getattr(opt, "motion_moe_local_min_residual_mag", 1.0))
        self.stable_gap = float(getattr(opt, "motion_moe_stable_gap", 0.15))
        self.stable_cost = float(getattr(opt, "motion_moe_stable_cost", 0.25))
        self.min_track_area = float(getattr(opt, "motion_moe_min_track_area", 64.0))
        self.small_object_safe = bool(getattr(opt, "motion_moe_small_object_safe", True))

    def route(self, C_IOU_row, C_cam_row, C_obj_row, global_cue, local_cue,
              track, det_scores=None, cls_id=-1):
        stats = self.row_stats(C_IOU_row)
        category_rule = self.category_rule(cls_id, track)
        conflict_score = self.conflict_score(stats)

        if self.mode == "safe_only":
            return RoutingDecision(
                selected_expert="safe_keep_old",
                alpha=0.0,
                expert_confidence=0.0,
                conflict_score=conflict_score,
                reason="mode=safe_only",
                top1_cost=stats["top1_cost"],
                top1_top2_gap=stats["gap"],
                close_candidate_count=stats["close_count"],
                category_rule=category_rule,
            )
        if self.mode == "kf_only":
            return RoutingDecision(
                selected_expert="kf_motion",
                alpha=0.0,
                expert_confidence=1.0,
                conflict_score=conflict_score,
                reason="mode=kf_only",
                top1_cost=stats["top1_cost"],
                top1_top2_gap=stats["gap"],
                close_candidate_count=stats["close_count"],
                category_rule=category_rule,
            )

        if self.small_object_safe and self.track_area(track) < self.min_track_area:
            return self.safe(stats, conflict_score, "small_object_safe", category_rule)

        if stats["top1_cost"] <= self.stable_cost and stats["gap"] >= self.stable_gap:
            return self.safe(stats, conflict_score, "stable_iou_motion", category_rule)

        local_ok, local_reason = self.local_ok(local_cue, stats, category_rule)
        camera_ok, camera_reason = self.camera_ok(global_cue, category_rule)

        if self.mode == "local_only":
            if local_ok:
                return self.decision("local_object_motion", local_cue.local_confidence, stats, conflict_score,
                                     "mode=local_only; " + local_reason, category_rule)
            return self.safe(stats, conflict_score, "mode=local_only; " + local_reason, category_rule)

        if self.mode == "camera_only":
            if camera_ok:
                return self.decision("uav_camera_motion", global_cue.global_confidence, stats, conflict_score,
                                     "mode=camera_only; " + camera_reason, category_rule)
            return self.safe(stats, conflict_score, "mode=camera_only; " + camera_reason, category_rule)

        if local_ok:
            return self.decision("local_object_motion", local_cue.local_confidence, stats, conflict_score,
                                 local_reason, category_rule)
        if camera_ok:
            return self.decision("uav_camera_motion", global_cue.global_confidence, stats, conflict_score,
                                 camera_reason, category_rule)

        if stats["top1_cost"] < 0.75:
            return RoutingDecision(
                selected_expert="kf_motion",
                alpha=0.0,
                expert_confidence=1.0,
                conflict_score=conflict_score,
                reason="motion cues unreliable; keep kf_motion",
                top1_cost=stats["top1_cost"],
                top1_top2_gap=stats["gap"],
                close_candidate_count=stats["close_count"],
                category_rule=category_rule,
            )
        return self.safe(stats, conflict_score, "motion cues unreliable and weak C_IOU", category_rule)

    def local_ok(self, cue, stats, category_rule):
        if cue is None or not cue.valid:
            return False, "local invalid"
        min_conf = self.local_min_conf
        min_points = self.local_min_points
        min_direction = self.local_min_direction
        if category_rule == "person_local_bias":
            min_conf -= 0.05
            min_direction -= 0.05
        if cue.local_confidence < min_conf:
            return False, "local_confidence below threshold"
        if cue.valid_point_count < min_points:
            return False, "local points below threshold"
        if cue.direction_consistency < min_direction:
            return False, "local direction inconsistent"
        if cue.residual_magnitude < self.local_min_residual:
            return False, "local residual too small"
        if not self.ambiguous(stats):
            return False, "row not ambiguous for local"
        return True, "ambiguous row with reliable local residual"

    def camera_ok(self, cue, category_rule):
        if cue is None or not cue.valid:
            return False, "global invalid"
        min_conf = self.global_min_conf
        min_motion = self.global_min_motion
        if category_rule == "vehicle_camera_bias":
            min_conf -= 0.03
            min_motion *= 0.8
        if cue.global_confidence < min_conf:
            return False, "global confidence below threshold"
        if cue.inlier_ratio < self.global_min_inlier_ratio:
            return False, "global inlier ratio below threshold"
        if cue.spatial_coverage < self.global_min_coverage:
            return False, "global coverage below threshold"
        if cue.reprojection_error > self.global_max_reproj_error:
            return False, "global reprojection error too high"
        if cue.global_motion_magnitude < min_motion:
            return False, "global motion too small"
        return True, "reliable UAV camera motion cue"

    def decision(self, expert, confidence, stats, conflict_score, reason, category_rule):
        alpha = self.base_alpha * float(confidence) * float(conflict_score)
        alpha = max(0.0, min(self.alpha_max, alpha))
        if alpha <= 1e-12:
            return self.safe(stats, conflict_score, reason + "; alpha zero", category_rule)
        return RoutingDecision(
            selected_expert=expert,
            alpha=alpha,
            expert_confidence=float(confidence),
            conflict_score=conflict_score,
            reason=reason,
            top1_cost=stats["top1_cost"],
            top1_top2_gap=stats["gap"],
            close_candidate_count=stats["close_count"],
            category_rule=category_rule,
        )

    @staticmethod
    def safe(stats, conflict_score, reason, category_rule):
        return RoutingDecision(
            selected_expert="safe_keep_old",
            alpha=0.0,
            expert_confidence=0.0,
            conflict_score=conflict_score,
            reason=reason,
            top1_cost=stats["top1_cost"],
            top1_top2_gap=stats["gap"],
            close_candidate_count=stats["close_count"],
            category_rule=category_rule,
        )

    def conflict_score(self, stats):
        gap_score = max(0.0, min(1.0, (self.stable_gap - stats["gap"]) / max(self.stable_gap, 1e-12)))
        close_score = min(1.0, max(0, stats["close_count"] - 1) / 3.0)
        high_cost_score = min(1.0, max(0.0, stats["top1_cost"] - self.stable_cost) /
                              max(1.0 - self.stable_cost, 1e-12))
        return float(max(gap_score, close_score, 0.5 * high_cost_score))

    def ambiguous(self, stats):
        return bool(stats["gap"] < self.stable_gap or stats["close_count"] >= 2)

    def row_stats(self, row):
        arr = np.asarray(row, dtype=float)
        finite = np.isfinite(arr)
        if arr.size == 0 or not np.any(finite):
            return {"top1": -1, "top2": -1, "top1_cost": 1.0, "top2_cost": 1.0, "gap": 0.0, "close_count": 0}
        safe = np.where(finite, arr, np.inf)
        order = np.argsort(safe)
        top1 = int(order[0])
        top2 = int(order[1]) if len(order) > 1 and np.isfinite(safe[order[1]]) else -1
        top1_cost = float(safe[top1])
        top2_cost = float(safe[top2]) if top2 >= 0 else top1_cost
        gap = max(0.0, top2_cost - top1_cost)
        close_count = int(np.sum(safe <= min(1.0, top1_cost + self.stable_gap)))
        return {"top1": top1, "top2": top2, "top1_cost": top1_cost, "top2_cost": top2_cost,
                "gap": gap, "close_count": close_count}

    @staticmethod
    def track_area(track):
        tlwh = np.asarray(getattr(track, "tlwh", [0, 0, 0, 0]), dtype=float)
        return float(max(0.0, tlwh[2]) * max(0.0, tlwh[3]))

    @staticmethod
    def category_rule(cls_id, track):
        # VisDrone-style IDs in this repo are 0-based. Keep this as a soft debug
        # hint only; routing remains conservative.
        if cls_id in (0, 1):
            return "person_local_bias"
        if cls_id in (3, 4, 5, 8):
            return "vehicle_camera_bias"
        return "default"
