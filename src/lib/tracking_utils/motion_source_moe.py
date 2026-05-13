import csv
import os

import numpy as np

from lib.tracking_utils.motion_moe_flow import MotionMoEFlow
from lib.tracking_utils.motion_source_experts import MotionSourceExperts
from lib.tracking_utils.motion_source_router import MotionSourceRouter
from lib.tracking_utils.motion_moe_types import GlobalMotionCue, LocalResidualCue


class MotionSourceMoE(object):
    """Optical-flow-guided motion-source MoE for AMOT first association."""

    FIELDNAMES = [
        "seq", "frame", "stage", "cls_id", "track_row", "track_id",
        "selected_expert", "alpha", "expert_confidence", "routing_reason",
        "category_rule", "conflict_score", "raw_alpha", "effective_alpha",
        "agreement_gate_enabled", "agreement_gate", "agreement_gate_pass",
        "agreement_gate_reason", "uncertain_amot", "expert_agrees_uni_topk",
        "expert_agrees_app_topk", "expert_top1_det", "expert_top1_det_score",
        "expert_top1_det_area", "track_area", "row_delta_norm", "row_delta_min",
        "row_delta_max", "delta_max", "C_IOU_top1", "C_IOU_top1_det",
        "C_MoE_top1", "C_MoE_top1_det", "C_App_top1_det",
        "C_uni_old_top1_det", "C_uni_moe_top1_det", "top1_changed",
        "C_uni_top1_changed", "top1_top2_gap_before", "top1_top2_gap_after",
        "C_uni_gap_before", "C_uni_gap_after", "C_uni_old_top1_cost",
        "C_uni_moe_top1_cost", "C_App_top1_cost",
        "global_valid", "global_confidence", "global_inlier_count",
        "global_inlier_ratio", "global_coverage", "global_reproj_error",
        "global_motion_magnitude", "residual_valid", "residual_magnitude",
        "residual_dx", "residual_dy", "direction_consistency",
        "local_valid_points", "local_valid_ratio", "local_confidence",
        "close_candidate_count", "mode", "probe_flow",
    ]

    def __init__(self, opt=None):
        self.opt = opt
        self.mode = str(getattr(opt, "motion_moe_mode", "full"))
        self.probe_flow = bool(getattr(opt, "motion_moe_probe_flow", False))
        self.debug = bool(getattr(opt, "motion_moe_debug", False))
        self.debug_file = str(getattr(opt, "motion_moe_debug_file", ""))
        self.enable_agreement_gate = bool(getattr(opt, "motion_moe_enable_agreement_gate", False))
        self.v11_debug = bool(getattr(opt, "motion_moe_v11_debug", False))
        self.delta_max = float(getattr(opt, "motion_moe_delta_max", 1.0))
        self.camera_alpha_max = getattr(opt, "motion_moe_camera_alpha_max", None)
        self.local_alpha_max = getattr(opt, "motion_moe_local_alpha_max", None)
        self.uni_gap_thresh = float(getattr(opt, "motion_moe_uni_gap_thresh", 0.05))
        self.iou_gap_thresh = float(getattr(opt, "motion_moe_iou_gap_thresh", 0.05))
        self.topk_agreement = int(getattr(opt, "motion_moe_topk_agreement", 3))
        self.min_det_score = float(getattr(opt, "motion_moe_min_det_score", 0.25))
        self.require_app_agreement = bool(getattr(opt, "motion_moe_require_app_agreement", False))
        self.require_uni_agreement = bool(getattr(opt, "motion_moe_require_uni_agreement", False))
        self.flow = MotionMoEFlow(opt)
        self.experts = MotionSourceExperts()
        self.router = MotionSourceRouter(opt)

    def build_motion_cost(self, tracks, detections, C_IOU, C_AMC, C_App,
                          prev_img=None, curr_img=None, frame_id=0,
                          seq_name="", cls_id=-1, stage="first"):
        C_IOU = np.asarray(C_IOU, dtype=float)
        C_AMC = np.asarray(C_AMC, dtype=float)
        C_App = np.asarray(C_App, dtype=float)
        C_MoE = C_IOU.copy()
        if C_IOU.size == 0 or C_IOU.shape[0] == 0 or C_IOU.shape[1] == 0:
            C_uni = self.uni_cost(C_AMC, C_MoE, C_App)
            return C_MoE, C_uni, []
        C_uni_old = self.uni_cost(C_AMC, C_IOU, C_App)

        global_cue = GlobalMotionCue(reason="not_computed")
        local_cues = [LocalResidualCue(track_id=getattr(track, "track_id", -1), reason="not_computed")
                      for track in tracks]
        C_cam = C_IOU.copy()
        C_obj = C_IOU.copy()

        should_compute_flow = (
            prev_img is not None and curr_img is not None and frame_id > 1 and
            (self.mode not in ("safe_only", "kf_only") or self.probe_flow)
        )
        if should_compute_flow:
            prev_boxes = [self.experts.prev_track_tlwh(track) for track in tracks]
            curr_boxes = [self.experts.track_tlwh(det) for det in detections]
            packet = self.flow.prepare(prev_img, curr_img, prev_boxes, curr_boxes)
            global_cue = packet.get("global_cue", global_cue)
            if global_cue.affine_matrix is not None:
                C_cam = self.experts.compute_camera_cost(tracks, detections, global_cue)
                local_cues = [
                    self.flow.estimate_local(
                        packet.get("prev_gray"),
                        packet.get("curr_gray"),
                        self.experts.prev_track_tlwh(track),
                        global_cue,
                        track_id=getattr(track, "track_id", -1),
                    )
                    for track in tracks
                ]
                C_obj = self.experts.compute_local_object_cost(tracks, detections, global_cue, local_cues)

        det_scores = [float(getattr(det, "score", 0.0)) for det in detections]
        debug_records = []
        for row, track in enumerate(tracks):
            C_cam_row = C_cam[row] if C_cam.shape == C_IOU.shape else C_IOU[row]
            C_obj_row = C_obj[row] if C_obj.shape == C_IOU.shape else C_IOU[row]
            decision = self.router.route(
                C_IOU[row],
                C_cam_row,
                C_obj_row,
                global_cue,
                local_cues[row] if row < len(local_cues) else None,
                track,
                det_scores=det_scores,
                cls_id=cls_id,
            )
            raw_alpha = 0.0 if self.probe_flow else self.cap_alpha(decision.selected_expert, decision.alpha)
            expert_row = C_IOU[row]
            if decision.selected_expert == "uav_camera_motion" and C_cam.shape == C_IOU.shape:
                expert_row = C_cam_row
            elif decision.selected_expert == "local_object_motion" and C_obj.shape == C_IOU.shape:
                expert_row = C_obj_row
            elif decision.selected_expert == "kf_motion":
                expert_row = C_IOU[row]

            gate_info = self.agreement_gate(
                decision,
                track,
                detections,
                C_IOU[row],
                expert_row,
                C_App[row],
                C_uni_old[row],
                global_cue,
                local_cues[row] if row < len(local_cues) else None,
            )
            effective_alpha = raw_alpha * float(gate_info["gate"])
            delta = np.clip(
                expert_row - C_IOU[row],
                -abs(self.delta_max),
                abs(self.delta_max),
            )
            C_MoE[row, :] = C_IOU[row, :] + effective_alpha * delta
            C_MoE[row, :] = np.clip(C_MoE[row, :], 0.0, 1.0)
            C_uni_moe_row = self.uni_cost(C_AMC[row], C_MoE[row], C_App[row])
            self._set_track_debug(track, decision, effective_alpha)
            debug_records.append(self.debug_record(
                seq_name, frame_id, stage, cls_id, row, track,
                decision, raw_alpha, effective_alpha, gate_info, C_IOU[row],
                expert_row, C_MoE[row], C_App[row], C_uni_old[row],
                C_uni_moe_row, detections,
                global_cue,
                local_cues[row] if row < len(local_cues) else None,
            ))

        C_uni = self.uni_cost(C_AMC, C_MoE, C_App)
        if self.debug and self.debug_file:
            self.write_debug(debug_records)
        return C_MoE, C_uni, debug_records

    @staticmethod
    def uni_cost(C_AMC, C_MoE, C_App):
        motion = np.asarray(C_AMC, dtype=float) * np.asarray(C_MoE, dtype=float)
        return 1.0 - (1.0 - motion) * (1.0 - np.asarray(C_App, dtype=float))

    def cap_alpha(self, expert, alpha):
        alpha = float(alpha)
        if expert == "uav_camera_motion" and self.camera_alpha_max is not None:
            alpha = min(alpha, float(self.camera_alpha_max))
        elif expert == "local_object_motion" and self.local_alpha_max is not None:
            alpha = min(alpha, float(self.local_alpha_max))
        return max(0.0, alpha)

    def agreement_gate(self, decision, track, detections, C_IOU_row, expert_row,
                       C_App_row, C_uni_old_row, global_cue, local_cue):
        expert = decision.selected_expert
        if expert in ("safe_keep_old", "kf_motion") or decision.alpha <= 0.0:
            return self.gate_result(0.0, "safe_or_kf", False, False, False)
        if not self.enable_agreement_gate:
            return self.gate_result(1.0, "agreement_gate_disabled", True, True, True)

        iou_stats = self.top_stats(C_IOU_row)
        uni_stats = self.top_stats(C_uni_old_row)
        expert_stats = self.top_stats(expert_row)
        app_topk = self.topk(C_App_row, self.topk_agreement)
        uni_topk = self.topk(C_uni_old_row, self.topk_agreement)
        expert_top1 = expert_stats["top1"]
        in_uni = expert_top1 in uni_topk
        in_app = expert_top1 in app_topk
        uncertain = (
            uni_stats["gap"] <= self.uni_gap_thresh or
            iou_stats["gap"] <= self.iou_gap_thresh or
            decision.close_candidate_count >= 2
        )
        if not uncertain:
            return self.gate_result(0.0, "blocked: amot stable", False, in_uni, in_app)

        if self.require_uni_agreement and not in_uni:
            return self.gate_result(0.0, "blocked: no C_uni topk agreement", True, in_uni, in_app)
        if self.require_app_agreement and not in_app:
            return self.gate_result(0.0, "blocked: no C_App topk agreement", True, in_uni, in_app)
        if not self.require_uni_agreement and not self.require_app_agreement and not (in_uni or in_app):
            return self.gate_result(0.0, "blocked: no C_uni/C_App topk agreement", True, in_uni, in_app)

        det_score = self.det_score(detections, expert_top1)
        if det_score < self.min_det_score:
            return self.gate_result(0.0, "blocked: low detection score", True, in_uni, in_app)

        det_area = self.det_area(detections, expert_top1)
        track_area = self.track_area(track)
        small_safe = bool(getattr(self.opt, "motion_moe_small_object_safe", True))
        min_area = float(getattr(self.opt, "motion_moe_min_track_area", 64.0))
        if small_safe and min(det_area, track_area) < min_area:
            return self.gate_result(0.0, "blocked: small target", True, in_uni, in_app)

        if expert == "uav_camera_motion":
            ok = (
                global_cue is not None and global_cue.valid and
                global_cue.global_confidence >= float(getattr(self.opt, "motion_moe_global_min_conf", 0.45)) and
                global_cue.inlier_ratio >= float(getattr(self.opt, "motion_moe_global_min_inlier_ratio", 0.35)) and
                global_cue.reprojection_error <= float(getattr(self.opt, "motion_moe_global_max_reproj_error", 4.0))
            )
            if not ok:
                return self.gate_result(0.0, "blocked: camera quality", True, in_uni, in_app)
        elif expert == "local_object_motion":
            ok = (
                local_cue is not None and local_cue.valid and
                local_cue.local_confidence >= float(getattr(self.opt, "motion_moe_local_min_conf", 0.45)) and
                local_cue.valid_point_count >= int(getattr(self.opt, "motion_moe_local_min_points", 6)) and
                local_cue.direction_consistency >= float(getattr(self.opt, "motion_moe_local_min_direction_consistency", 0.45)) and
                local_cue.residual_magnitude >= float(getattr(self.opt, "motion_moe_local_min_residual_mag", 1.0))
            )
            if not ok:
                return self.gate_result(0.0, "blocked: local quality", True, in_uni, in_app)

        return self.gate_result(1.0, "passed", True, in_uni, in_app)

    @staticmethod
    def gate_result(gate, reason, uncertain, in_uni, in_app):
        return {
            "gate": float(gate),
            "reason": reason,
            "pass": int(gate > 0.0),
            "uncertain": int(bool(uncertain)),
            "in_uni": int(bool(in_uni)),
            "in_app": int(bool(in_app)),
        }

    def debug_record(self, seq, frame, stage, cls_id, row, track, decision,
                     raw_alpha, effective_alpha, gate_info, C_IOU_row,
                     expert_row, C_MoE_row, C_App_row, C_uni_old_row,
                     C_uni_moe_row, detections, global_cue, local_cue):
        before = self.top_stats(C_IOU_row)
        after = self.top_stats(C_MoE_row)
        app = self.top_stats(C_App_row)
        uni_before = self.top_stats(C_uni_old_row)
        uni_after = self.top_stats(C_uni_moe_row)
        expert = self.top_stats(expert_row)
        row_delta = np.asarray(C_MoE_row, dtype=float) - np.asarray(C_IOU_row, dtype=float)
        local_cue = local_cue or LocalResidualCue(track_id=getattr(track, "track_id", -1))
        return {
            "seq": seq or "",
            "frame": int(frame),
            "stage": stage,
            "cls_id": int(cls_id),
            "track_row": int(row),
            "track_id": int(getattr(track, "track_id", -1)),
            "selected_expert": decision.selected_expert,
            "alpha": float(effective_alpha),
            "expert_confidence": float(decision.expert_confidence),
            "routing_reason": decision.reason,
            "category_rule": decision.category_rule,
            "conflict_score": float(decision.conflict_score),
            "raw_alpha": float(raw_alpha),
            "effective_alpha": float(effective_alpha),
            "agreement_gate_enabled": int(self.enable_agreement_gate),
            "agreement_gate": float(gate_info.get("gate", 0.0)),
            "agreement_gate_pass": int(gate_info.get("pass", 0)),
            "agreement_gate_reason": gate_info.get("reason", ""),
            "uncertain_amot": int(gate_info.get("uncertain", 0)),
            "expert_agrees_uni_topk": int(gate_info.get("in_uni", 0)),
            "expert_agrees_app_topk": int(gate_info.get("in_app", 0)),
            "expert_top1_det": int(expert["top1"]),
            "expert_top1_det_score": float(self.det_score(detections, expert["top1"])),
            "expert_top1_det_area": float(self.det_area(detections, expert["top1"])),
            "track_area": float(self.track_area(track)),
            "row_delta_norm": float(np.linalg.norm(row_delta)) if row_delta.size else 0.0,
            "row_delta_min": float(np.min(row_delta)) if row_delta.size else 0.0,
            "row_delta_max": float(np.max(row_delta)) if row_delta.size else 0.0,
            "delta_max": float(self.delta_max),
            "C_IOU_top1": int(before["top1"]),
            "C_IOU_top1_det": int(before["top1"]),
            "C_MoE_top1": int(after["top1"]),
            "C_MoE_top1_det": int(after["top1"]),
            "C_App_top1_det": int(app["top1"]),
            "C_uni_old_top1_det": int(uni_before["top1"]),
            "C_uni_moe_top1_det": int(uni_after["top1"]),
            "top1_changed": int(before["top1"] != after["top1"]),
            "C_uni_top1_changed": int(uni_before["top1"] != uni_after["top1"]),
            "top1_top2_gap_before": float(before["gap"]),
            "top1_top2_gap_after": float(after["gap"]),
            "C_uni_gap_before": float(uni_before["gap"]),
            "C_uni_gap_after": float(uni_after["gap"]),
            "C_uni_old_top1_cost": float(uni_before["top1_cost"]),
            "C_uni_moe_top1_cost": float(uni_after["top1_cost"]),
            "C_App_top1_cost": float(app["top1_cost"]),
            "global_valid": int(bool(global_cue.valid)),
            "global_confidence": float(global_cue.global_confidence),
            "global_inlier_count": int(global_cue.inlier_count),
            "global_inlier_ratio": float(global_cue.inlier_ratio),
            "global_coverage": float(global_cue.spatial_coverage),
            "global_reproj_error": float(global_cue.reprojection_error),
            "global_motion_magnitude": float(global_cue.global_motion_magnitude),
            "residual_valid": int(bool(local_cue.valid)),
            "residual_magnitude": float(local_cue.residual_magnitude),
            "residual_dx": float(local_cue.residual_dx),
            "residual_dy": float(local_cue.residual_dy),
            "direction_consistency": float(local_cue.direction_consistency),
            "local_valid_points": int(local_cue.valid_point_count),
            "local_valid_ratio": float(local_cue.valid_ratio),
            "local_confidence": float(local_cue.local_confidence),
            "close_candidate_count": int(decision.close_candidate_count),
            "mode": self.mode,
            "probe_flow": int(self.probe_flow),
        }

    @staticmethod
    def top_stats(row):
        arr = np.asarray(row, dtype=float)
        finite = np.isfinite(arr)
        if arr.size == 0 or not np.any(finite):
            return {
                "top1": -1,
                "top2": -1,
                "top1_cost": 1.0,
                "top2_cost": 1.0,
                "gap": 0.0,
            }
        safe = np.where(finite, arr, np.inf)
        order = np.argsort(safe)
        top1 = int(order[0])
        top2 = int(order[1]) if len(order) > 1 and np.isfinite(safe[order[1]]) else -1
        gap = float(safe[top2] - safe[top1]) if top2 >= 0 else 0.0
        return {
            "top1": top1,
            "top2": top2,
            "top1_cost": float(safe[top1]),
            "top2_cost": float(safe[top2]) if top2 >= 0 else float(safe[top1]),
            "gap": max(0.0, gap),
        }

    @staticmethod
    def topk(row, k):
        arr = np.asarray(row, dtype=float)
        finite = np.isfinite(arr)
        if arr.size == 0 or not np.any(finite):
            return []
        safe = np.where(finite, arr, np.inf)
        return [int(idx) for idx in np.argsort(safe)[:max(1, int(k))] if np.isfinite(safe[idx])]

    @staticmethod
    def det_score(detections, det_idx):
        if det_idx < 0 or det_idx >= len(detections):
            return 0.0
        return float(getattr(detections[det_idx], "score", 0.0))

    @staticmethod
    def det_area(detections, det_idx):
        if det_idx < 0 or det_idx >= len(detections):
            return 0.0
        tlwh = np.asarray(getattr(detections[det_idx], "tlwh", [0, 0, 0, 0]), dtype=float)
        return float(max(0.0, tlwh[2]) * max(0.0, tlwh[3]))

    @staticmethod
    def track_area(track):
        tlwh = np.asarray(getattr(track, "tlwh", [0, 0, 0, 0]), dtype=float)
        return float(max(0.0, tlwh[2]) * max(0.0, tlwh[3]))

    def write_debug(self, records):
        if not records:
            return
        parent = os.path.dirname(self.debug_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        exists = os.path.isfile(self.debug_file) and os.path.getsize(self.debug_file) > 0
        with open(self.debug_file, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if not exists:
                writer.writeheader()
            for row in records:
                writer.writerow({key: row.get(key, "") for key in self.FIELDNAMES})

    @staticmethod
    def _set_track_debug(track, decision, alpha):
        track.motion_moe_selected_expert = decision.selected_expert
        track.motion_moe_alpha = float(alpha)
        track.motion_moe_expert_confidence = float(decision.expert_confidence)
        track.motion_moe_routing_reason = decision.reason
