import numpy as np

from lib.tracking_utils.conflict_debug import ConflictDebugWriter, format_matches
from lib.tracking_utils.conflict_graph import ConflictGraphBuilder
from lib.tracking_utils.conflict_moe_experts import ConflictMoEExperts
from lib.tracking_utils.conflict_moe_router import ConflictMoERouter
from lib.tracking_utils.conflict_safety import ConflictSafetyVerifier
from lib.tracking_utils.conflict_types import CostBundle, LocalAssignmentResult


class ConflictAssociationRefiner(object):
    """Tracker-agnostic local reassignment refiner for first-stage matching."""

    def __init__(self, opt=None, linear_assignment=None):
        self.opt = opt
        self.stage = str(getattr(opt, "conflict_refiner_stage", "first"))
        self.safe_mode = str(getattr(opt, "conflict_refiner_safe_mode", "strict"))
        self.ablation = str(getattr(opt, "conflict_refiner_ablation", "full"))
        self.builder = ConflictGraphBuilder(opt)
        self.router = ConflictMoERouter(opt)
        self.experts = ConflictMoEExperts(opt)
        self.safety = ConflictSafetyVerifier(opt)
        self.linear_assignment = linear_assignment
        debug_path = getattr(opt, "conflict_refiner_debug_file", "")
        if not debug_path and bool(getattr(opt, "conflict_refiner_debug", False)):
            debug_path = getattr(opt, "association_debug_file", "")
        self.debug_writer = ConflictDebugWriter(debug_path) if bool(getattr(opt, "conflict_refiner_debug", False)) else None

    def refine(self, tracks, detections, base_cost, base_matches, unmatched_tracks,
               unmatched_dets, delta_base_cost=None, delta_expert_cost=None,
               match_thresh=0.6, seq="", frame=0, stage="first", cls_id=-1):
        if stage != self.stage or self.safe_mode == "all_safe":
            return base_matches, unmatched_tracks, unmatched_dets, []
        if self.linear_assignment is None:
            raise RuntimeError("ConflictAssociationRefiner requires a linear_assignment callback")

        cost = np.asarray(base_cost, dtype=float)
        base_matches = self._normalise_matches(base_matches)
        if cost.size == 0 or cost.shape[0] == 0 or cost.shape[1] == 0:
            matches, u_tracks, u_dets = self._pack_assignment(cost.shape, base_matches)
            return matches, u_tracks, u_dets, []

        self._reset_track_debug(tracks)
        delta_base = np.asarray(delta_base_cost, dtype=float) if delta_base_cost is not None else cost
        delta_expert = np.asarray(delta_expert_cost, dtype=float) if delta_expert_cost is not None else delta_base
        if delta_base.shape != cost.shape:
            delta_base = cost
        if delta_expert.shape != cost.shape:
            delta_expert = delta_base

        bundle = CostBundle(
            C_base=cost,
            track_indices=list(range(cost.shape[0])),
            det_indices=list(range(cost.shape[1])),
            stage=stage,
            cls_id=cls_id,
        )
        subgraphs = self.builder.build(bundle, base_matches=base_matches)
        if not subgraphs:
            matches, u_tracks, u_dets = self._pack_assignment(cost.shape, base_matches)
            return matches, u_tracks, u_dets, []

        accepted_matches = list(base_matches)
        results = []
        frame_changes_used = 0
        used_rows = set()
        used_cols = set()
        for subgraph in subgraphs:
            if used_rows.intersection(subgraph.track_rows) or used_cols.intersection(subgraph.det_cols):
                result = self._reject_result(subgraph, base_matches, "overlapping_subgraph")
                results.append(result)
                self._write_debug(seq, frame, stage, cls_id, subgraph, result, tracks, detections)
                continue

            old_matches = [
                (row, det) for row, det in accepted_matches
                if row in subgraph.track_rows and det in subgraph.det_cols
            ]
            boundary = [
                (row, det) for row, det in accepted_matches
                if (row in subgraph.track_rows) != (det in subgraph.det_cols)
            ]
            if boundary:
                result = self._reject_result(subgraph, old_matches, "boundary_old_match")
                results.append(result)
                self._write_debug(seq, frame, stage, cls_id, subgraph, result, tracks, detections)
                continue

            local_final, delta_norm, selected_expert, expert_conf = self._local_final_cost(
                subgraph, tracks, detections, delta_base, delta_expert)
            local_matches, _, _ = self.linear_assignment(local_final, thresh=match_thresh)
            local_matches = self._normalise_matches(local_matches)
            new_matches = [
                (subgraph.track_rows[row], subgraph.det_cols[det])
                for row, det in local_matches
            ]

            accepted, reject_reason, cost_gain, changed = self.safety.verify(
                subgraph, old_matches, new_matches, local_final, tracks, detections,
                expert_conf, frame_changes_used)
            result = LocalAssignmentResult(
                subgraph_id=subgraph.subgraph_id,
                old_matches=old_matches,
                new_matches=new_matches,
                accepted=bool(accepted),
                reject_reason=reject_reason,
                cost_gain=cost_gain,
                changed_assignment_count=changed,
                selected_expert=selected_expert,
                expert_conf=expert_conf,
                delta_norm=delta_norm,
            )
            results.append(result)
            self._write_debug(seq, frame, stage, cls_id, subgraph, result, tracks, detections)

            if accepted:
                remove_rows = set(subgraph.track_rows)
                remove_cols = set(subgraph.det_cols)
                accepted_matches = [
                    (row, det) for row, det in accepted_matches
                    if row not in remove_rows and det not in remove_cols
                ]
                accepted_matches.extend(new_matches)
                frame_changes_used += changed
                used_rows.update(subgraph.track_rows)
                used_cols.update(subgraph.det_cols)

        matches, u_tracks, u_dets = self._pack_assignment(cost.shape, accepted_matches)
        return matches, u_tracks, u_dets, results

    def _local_final_cost(self, subgraph, tracks, detections, delta_base, delta_expert):
        sub_cost = subgraph.base_cost_submatrix.copy()
        delta_sub = np.zeros_like(sub_cost, dtype=float)
        selected = []
        expert_confs = []
        delta_norms = []
        competing = self._competing_track_counts(delta_base)
        det_scores = [float(getattr(det, "score", 0.0)) for det in detections]

        for local_row, row in enumerate(subgraph.track_rows):
            route = self.router.route(
                delta_base[row],
                competing[row] if row < len(competing) else 0,
                det_scores,
                tracks[row],
            )
            route = self._apply_ablation(route)
            selected_expert = route.get("selected_expert", "safe_keep_old")
            if self.ablation == "no_delta":
                delta = np.zeros(delta_base.shape[1], dtype=float)
                delta_debug = self._zero_delta_debug()
                route["expert_conf"] = 1.0
            else:
                delta, delta_debug = self.experts.delta_cost(
                    selected_expert,
                    delta_base[row],
                    delta_expert[row],
                    route,
                )
            delta_sub[local_row, :] = delta[subgraph.det_cols]
            selected.append(selected_expert)
            expert_confs.append(float(route.get("expert_conf", 0.0)))
            delta_norms.append(float(delta_debug.get("delta_norm", 0.0)))
            self._set_track_debug(tracks[row], route, delta_debug)

        local_final = sub_cost + delta_sub
        selected_expert = self._dominant_expert(selected)
        expert_conf = max(expert_confs) if expert_confs else 0.0
        delta_norm = float(np.linalg.norm(delta_sub[np.isfinite(delta_sub)])) if np.any(np.isfinite(delta_sub)) else 0.0
        if delta_norm <= 0.0 and delta_norms:
            delta_norm = max(delta_norms)
        return local_final, delta_norm, selected_expert, expert_conf

    def _apply_ablation(self, route):
        route = dict(route)
        selected = route.get("selected_expert", "safe_keep_old")
        if self.ablation == "global_only" and selected != "global_motion":
            return self._safe_route(route, "ablation: global_only")
        if self.ablation == "residual_only" and selected != "local_residual":
            return self._safe_route(route, "ablation: residual_only")
        if self.ablation == "no_delta":
            route["selected_expert"] = "local_reassignment_only"
            route["keep_old_stable"] = False
            route["expert_conf"] = 1.0
            route["routing_reason"] = "ablation: local reassignment without expert delta"
        return route

    @staticmethod
    def _safe_route(route, reason):
        route["selected_expert"] = "safe_keep_old"
        route["keep_old_stable"] = True
        route["routing_reason"] = reason
        route["expert_conf"] = 0.0
        route["stopped_by_safe"] = True
        return route

    @staticmethod
    def _dominant_expert(selected):
        for name in ("local_residual", "global_motion", "local_reassignment_only"):
            if name in selected:
                return name
        return "safe_keep_old"

    @staticmethod
    def _normalise_matches(matches):
        if matches is None:
            return []
        arr = np.asarray(matches)
        if arr.size == 0:
            return []
        arr = arr.reshape(-1, 2)
        return [(int(row), int(det)) for row, det in arr]

    @staticmethod
    def _pack_assignment(shape, matches):
        matches = sorted([(int(row), int(det)) for row, det in matches], key=lambda item: (item[0], item[1]))
        matched_rows = set(row for row, _ in matches)
        matched_dets = set(det for _, det in matches)
        arr = np.asarray(matches, dtype=int).reshape(-1, 2) if matches else np.empty((0, 2), dtype=int)
        u_tracks = np.asarray([row for row in range(shape[0]) if row not in matched_rows], dtype=int)
        u_dets = np.asarray([det for det in range(shape[1]) if det not in matched_dets], dtype=int)
        return arr, u_tracks, u_dets

    @staticmethod
    def _competing_track_counts(cost_matrix):
        if cost_matrix is None or cost_matrix.size == 0 or cost_matrix.shape[1] == 0:
            return np.zeros((cost_matrix.shape[0] if cost_matrix is not None else 0,), dtype=int)
        finite = np.isfinite(cost_matrix)
        safe = np.where(finite, cost_matrix, np.inf)
        top_det = np.argmin(safe, axis=1)
        counts = {}
        for row, det in enumerate(top_det):
            if not np.isfinite(safe[row, det]):
                continue
            counts[int(det)] = counts.get(int(det), 0) + 1
        return np.asarray([counts.get(int(det), 0) for det in top_det], dtype=int)

    @staticmethod
    def _zero_delta_debug():
        return {
            "delta_norm": 0.0,
            "delta_norm_before": 0.0,
            "delta_norm_after": 0.0,
            "delta_min": 0.0,
            "delta_max": 0.0,
            "expert_top1_det": -1,
            "base_top1_det": -1,
            "alpha": 0.0,
            "leverage_score": 0.0,
            "confidence_scale": 1.0,
            "max_delta_clip_applied": 0,
        }

    def _reject_result(self, subgraph, old_matches, reason):
        return LocalAssignmentResult(
            subgraph_id=subgraph.subgraph_id,
            old_matches=list(old_matches),
            new_matches=list(old_matches),
            accepted=False,
            reject_reason=reason,
            cost_gain=0.0,
            changed_assignment_count=0,
            selected_expert="safe_keep_old",
            expert_conf=0.0,
            delta_norm=0.0,
        )

    def _write_debug(self, seq, frame, stage, cls_id, subgraph, result, tracks, detections):
        if self.debug_writer is None:
            return
        gaps = subgraph.top_gap_stats or {}
        row = {
            "seq": seq or "",
            "frame": int(frame),
            "stage": stage,
            "cls_id": int(cls_id),
            "subgraph_id": int(subgraph.subgraph_id),
            "selected_expert": result.selected_expert,
            "old_matches": format_matches(result.old_matches, tracks, detections),
            "new_matches": format_matches(result.new_matches, tracks, detections),
            "accepted": int(result.accepted),
            "reject_reason": result.reject_reason,
            "delta_norm": float(result.delta_norm),
            "cost_gain": float(result.cost_gain),
            "changed_assignment_count": int(result.changed_assignment_count),
            "track_rows": "|".join(str(row) for row in subgraph.track_rows),
            "det_cols": "|".join(str(det) for det in subgraph.det_cols),
            "conflict_score": float(subgraph.conflict_score),
            "top_gap_min": float(gaps.get("min", 0.0)),
            "top_gap_mean": float(gaps.get("mean", 0.0)),
            "top_gap_max": float(gaps.get("max", 0.0)),
            "competing_tracks": int(subgraph.competing_tracks),
            "close_candidate_count": int(subgraph.close_candidate_count),
            "expert_conf": float(result.expert_conf),
            "safe_mode": self.safe_mode,
        }
        self.debug_writer.write(row)

    def _reset_track_debug(self, tracks):
        for track in tracks:
            track.conflict_moe_selected_expert = "safe_keep_old"
            track.conflict_moe_routing_reason = ""
            track.conflict_moe_ambiguous = False
            track.conflict_moe_enabled = False
            track.conflict_moe_stopped_by_safe = False
            track.conflict_moe_ambiguity_score = 0.0
            track.conflict_moe_base_gap = 0.0
            track.conflict_moe_close_count = 0
            track.conflict_moe_competing_tracks = 0
            track.conflict_moe_detection_score_gap = 0.0
            track.conflict_moe_expert_conf = 0.0
            track.conflict_moe_flow_expert = ""
            track.conflict_moe_delta_norm = 0.0
            track.conflict_moe_delta_min = 0.0
            track.conflict_moe_delta_max = 0.0
            track.conflict_moe_delta_norm_before = 0.0
            track.conflict_moe_delta_norm_after = 0.0
            track.conflict_moe_leverage_score = 0.0
            track.conflict_moe_confidence_scale = 0.0
            track.conflict_moe_max_delta_clip_applied = 0
            track.conflict_moe_expert_top1_det = -1
            track.conflict_moe_alpha = 0.0

    @staticmethod
    def _set_track_debug(track, route, delta_debug):
        track.conflict_moe_selected_expert = route.get("selected_expert", "safe_keep_old")
        track.conflict_moe_routing_reason = route.get("routing_reason", "")
        track.conflict_moe_ambiguous = bool(route.get("ambiguity_score", 0.0) > 0.0 and
                                            route.get("close_candidate_count", 0) > 0)
        track.conflict_moe_enabled = not bool(route.get("keep_old_stable", True))
        track.conflict_moe_stopped_by_safe = bool(route.get("stopped_by_safe", False))
        track.conflict_moe_ambiguity_score = float(route.get("ambiguity_score", 0.0))
        track.conflict_moe_base_gap = float(route.get("top1_top2_gap", 0.0))
        track.conflict_moe_close_count = int(route.get("close_candidate_count", 0))
        track.conflict_moe_competing_tracks = int(route.get("competing_tracks", 0))
        track.conflict_moe_detection_score_gap = float(route.get("detection_score_gap", 0.0))
        track.conflict_moe_expert_conf = float(route.get("expert_conf", 0.0))
        track.conflict_moe_flow_expert = route.get("flow_expert", "")
        track.conflict_moe_delta_norm = float(delta_debug.get("delta_norm", 0.0))
        track.conflict_moe_delta_min = float(delta_debug.get("delta_min", 0.0))
        track.conflict_moe_delta_max = float(delta_debug.get("delta_max", 0.0))
        track.conflict_moe_delta_norm_before = float(delta_debug.get("delta_norm_before", 0.0))
        track.conflict_moe_delta_norm_after = float(delta_debug.get("delta_norm_after", 0.0))
        track.conflict_moe_leverage_score = float(delta_debug.get("leverage_score", 0.0))
        track.conflict_moe_confidence_scale = float(delta_debug.get("confidence_scale", 0.0))
        track.conflict_moe_max_delta_clip_applied = int(delta_debug.get("max_delta_clip_applied", 0))
        track.conflict_moe_expert_top1_det = int(delta_debug.get("expert_top1_det", -1))
        track.conflict_moe_alpha = float(delta_debug.get("alpha", 0.0))
