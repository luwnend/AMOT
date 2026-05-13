import numpy as np

from lib.tracking_utils.conflict_debug import ConflictCostDebugWriter
from lib.tracking_utils.conflict_graph import ConflictGraphBuilder
from lib.tracking_utils.conflict_moe_experts import ConflictMoEExperts
from lib.tracking_utils.conflict_moe_router import ConflictMoERouter
from lib.tracking_utils.conflict_types import CostBundle


class ConflictMoECostRefiner(object):
    """Pre-assignment, tracker-agnostic Conflict-MoE cost refiner.

    The module refines a cost matrix only. It never outputs matches; Hungarian
    assignment and tracker updates remain owned by the caller.
    """

    def __init__(self, opt=None):
        self.graph_builder = ConflictGraphBuilder(opt)
        self.router = ConflictMoERouter(opt)
        self.experts = ConflictMoEExperts(opt)
        self.expert_mode = str(getattr(opt, "conflict_cost_expert_mode", "full"))
        self.max_modified_rows = int(getattr(opt, "conflict_cost_max_modified_rows_per_frame", 128))
        self.min_conflict_score = float(getattr(opt, "conflict_cost_min_conflict_score", 0.0))
        self.apply_scope = str(getattr(opt, "conflict_cost_apply_scope", "all_dets"))
        self.debug = bool(getattr(opt, "conflict_cost_refiner_debug", False))
        debug_path = getattr(opt, "conflict_cost_refiner_debug_file", "")
        self.debug_writer = ConflictCostDebugWriter(debug_path) if self.debug else None

    def refine(self, tracks, detections, C_base, C_expert=None, seq_name="", frame_id=0,
               cls_id=-1, stage="first"):
        base = np.asarray(C_base, dtype=float)
        refined = base.copy()
        if base.size == 0 or base.shape[0] == 0 or base.shape[1] == 0:
            return refined, []

        self._reset_track_debug(tracks)
        expert = np.asarray(C_expert, dtype=float) if C_expert is not None else base
        if expert.shape != base.shape:
            expert = base

        bundle = CostBundle(
            C_base=base,
            track_indices=list(range(base.shape[0])),
            det_indices=list(range(base.shape[1])),
            stage=stage,
            cls_id=cls_id,
        )
        components = self.graph_builder.build(bundle, base_matches=None)
        debug_records = []
        modified_rows = set()

        for component in components:
            if component.skip_reason:
                debug_records.append(self._debug_record(
                    component, seq_name, frame_id, stage, cls_id,
                    selected_expert="safe_keep_old", expert_conf=0.0,
                    route_reason="", modified=False, modified_rows=[],
                    skip_reason=component.skip_reason, delta=None))
                continue
            if component.conflict_score < self.min_conflict_score:
                debug_records.append(self._debug_record(
                    component, seq_name, frame_id, stage, cls_id,
                    selected_expert="safe_keep_old", expert_conf=0.0,
                    route_reason="", modified=False, modified_rows=[],
                    skip_reason="low_conflict_score", delta=None))
                continue

            component_modified_rows = []
            component_delta = np.zeros_like(component.base_cost_submatrix, dtype=float)
            selected_for_component = "safe_keep_old"
            max_conf = 0.0
            reasons = []
            competing = self._competing_track_counts(base)
            det_scores = [float(getattr(det, "score", 0.0)) for det in detections]

            for local_row, row in enumerate(component.track_rows):
                if len(modified_rows) >= self.max_modified_rows:
                    reasons.append("max_modified_rows_per_frame")
                    continue
                route = self.router.route(
                    base[row],
                    competing[row] if row < len(competing) else 0,
                    det_scores,
                    tracks[row],
                )
                route = self._apply_expert_mode(route)
                selected = route.get("selected_expert", "safe_keep_old")
                selected_for_component = self._dominant_expert(selected_for_component, selected)
                max_conf = max(max_conf, float(route.get("expert_conf", 0.0)))
                if route.get("routing_reason", ""):
                    reasons.append(route.get("routing_reason", ""))

                delta, delta_debug = self.experts.delta_cost(
                    selected,
                    base[row],
                    expert[row],
                    route,
                )
                self._set_track_debug(tracks[row], route, delta_debug)
                if route.get("keep_old_stable", True):
                    continue

                cols = self._cols_for_row(component, delta)
                if not cols:
                    continue
                refined[row, cols] = refined[row, cols] + delta[cols]
                local_cols = [component.det_cols.index(col) for col in cols if col in component.det_cols]
                if local_cols:
                    component_delta[local_row, local_cols] = delta[[component.det_cols[col] for col in local_cols]]
                component_modified_rows.append(row)
                modified_rows.add(row)

            refined = np.clip(refined, 0.0, 1.0)
            debug_records.append(self._debug_record(
                component, seq_name, frame_id, stage, cls_id,
                selected_expert=selected_for_component,
                expert_conf=max_conf,
                route_reason="; ".join(sorted(set(reasons)))[:500],
                modified=bool(component_modified_rows),
                modified_rows=component_modified_rows,
                skip_reason="" if component_modified_rows else "safe_keep_old_or_no_delta",
                delta=component_delta,
            ))

        if self.debug_writer is not None:
            self.debug_writer.write_many(debug_records)
        return refined, debug_records

    def _cols_for_row(self, component, delta):
        if self.apply_scope == "component":
            return list(component.det_cols)
        # The old cost-only implementation changed a selected row over all
        # detection candidates before Hungarian. Keeping that scope preserves the
        # observed assignment-level signal while components remain the conflict
        # discovery/debug unit.
        return [int(col) for col in range(delta.shape[0]) if np.isfinite(delta[col])]

    def _apply_expert_mode(self, route):
        route = dict(route)
        selected = route.get("selected_expert", "safe_keep_old")
        if self.expert_mode == "safe_only":
            return self._safe_route(route, "expert_mode=safe_only")
        if self.expert_mode == "global_only" and selected != "global_motion":
            return self._safe_route(route, "expert_mode=global_only")
        if self.expert_mode == "residual_only" and selected != "local_residual":
            return self._safe_route(route, "expert_mode=residual_only")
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
    def _dominant_expert(current, selected):
        order = {"safe_keep_old": 0, "global_motion": 1, "local_residual": 2}
        return selected if order.get(selected, 0) >= order.get(current, 0) else current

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

    def _debug_record(self, component, seq, frame, stage, cls_id, selected_expert,
                      expert_conf, route_reason, modified, modified_rows,
                      skip_reason, delta):
        gaps = component.top_gap_stats or {}
        finite_delta = delta[np.isfinite(delta)] if delta is not None and delta.size else np.asarray([])
        return {
            "seq": seq or "",
            "frame": int(frame),
            "stage": stage,
            "cls_id": int(cls_id),
            "component_id": int(component.subgraph_id),
            "track_rows": "|".join(str(row) for row in component.track_rows),
            "det_cols": "|".join(str(det) for det in component.det_cols),
            "row_count": len(component.track_rows),
            "det_count": len(component.det_cols),
            "conflict_score": float(component.conflict_score),
            "top_gap_min": float(gaps.get("min", 0.0)),
            "top_gap_mean": float(gaps.get("mean", 0.0)),
            "top_gap_max": float(gaps.get("max", 0.0)),
            "competing_tracks": int(component.competing_tracks),
            "close_candidate_count": int(component.close_candidate_count),
            "selected_expert": selected_expert,
            "expert_conf": float(expert_conf),
            "route_reason": route_reason,
            "modified": int(bool(modified)),
            "modified_rows": "|".join(str(row) for row in sorted(set(modified_rows))),
            "skip_reason": skip_reason,
            "delta_norm": float(np.linalg.norm(finite_delta)) if finite_delta.size else 0.0,
            "delta_min": float(np.min(finite_delta)) if finite_delta.size else 0.0,
            "delta_max": float(np.max(finite_delta)) if finite_delta.size else 0.0,
            "expert_mode": self.expert_mode,
        }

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
