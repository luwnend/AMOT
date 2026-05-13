import csv
import os
from dataclasses import replace

import numpy as np

from lib.tracking_utils.conflict_graph import ConflictGraphBuilder
from lib.tracking_utils.conflict_moe_registry import ExpertRegistry
from lib.tracking_utils.conflict_types import CostBundle
from lib.tracking_utils.stage_aware_conflict_router import StageAwareConflictRouter, StageConfig


class StageAwareConflictMoERefiner(object):
    """Stage-aware pre-assignment Conflict-MoE cost refiner.

    The refiner only returns a refined cost matrix. It never changes matches
    directly and never touches tracker state.
    """

    FIELDNAMES = [
        "seq", "frame", "stage", "cls_id", "component_id", "track_rows",
        "det_cols", "row_count", "det_count", "conflict_score",
        "top_gap_min", "top_gap_mean", "top_gap_max", "competing_tracks",
        "close_candidate_count", "selected_expert", "modified",
        "modified_rows", "skip_reason", "route_reason", "stage_enabled",
        "stage_alpha", "stage_max_delta", "stage_min_conflict",
        "stage_min_det_score", "stage_safe_bias", "delta_norm",
        "delta_min", "delta_max", "mean_alpha", "max_alpha",
        "flow_conf_mean", "flow_residual_mean",
    ]

    def __init__(self, opt=None):
        self.opt = opt
        self.graph_builder = ConflictGraphBuilder(opt)
        self.router = StageAwareConflictRouter(opt)
        self.registry = ExpertRegistry()
        self.registry.register("safe_keep_old", self.safe_delta)
        self.registry.register("conflict_global", self.reference_delta)
        self.registry.register("conflict_residual", self.reference_delta)
        self.registry.register("kf_consistency", self.safe_delta)
        self.stage_configs = self.build_stage_configs(opt)
        self.enabled_stages = self.parse_enabled_stages(
            getattr(opt, "stage_aware_stages", "first,second,unconfirmed"))
        self.max_rows_global = int(getattr(opt, "stage_aware_max_modified_rows_per_frame", 64))
        self.debug = bool(getattr(opt, "stage_aware_conflict_debug", False))
        self.debug_file = str(getattr(opt, "stage_aware_conflict_debug_file", ""))

    def refine(self, tracks, detections, C_base, C_expert=None, seq_name="", frame_id=0,
               cls_id=-1, stage="first"):
        base = np.asarray(C_base, dtype=float)
        refined = base.copy()
        if base.size == 0 or base.shape[0] == 0 or base.shape[1] == 0:
            return refined, []

        base_config = self.stage_configs.get(stage, self.stage_configs["first"])
        config = replace(base_config, enabled=bool(base_config.enabled and stage in self.enabled_stages))
        expert = np.asarray(C_expert, dtype=float) if C_expert is not None else base
        if expert.shape != base.shape:
            expert = base

        self.reset_track_debug(tracks)
        bundle = CostBundle(
            C_base=base,
            track_indices=list(range(base.shape[0])),
            det_indices=list(range(base.shape[1])),
            stage=stage,
            cls_id=cls_id,
        )
        components = self.graph_builder.build(bundle, base_matches=None)
        det_scores = [float(getattr(det, "score", 0.0)) for det in detections]
        debug_rows = []
        modified_rows = set()

        if not config.enabled:
            debug_rows.append(self.debug_record(
                None, seq_name, frame_id, stage, cls_id, config,
                "safe_keep_old", False, [], "stage_disabled", "", np.asarray([]), [], [], []))
            self.write_debug(debug_rows)
            return refined, debug_rows

        for component in components:
            if component.skip_reason:
                debug_rows.append(self.debug_record(
                    component, seq_name, frame_id, stage, cls_id, config,
                    "safe_keep_old", False, [], component.skip_reason, "", np.asarray([]), [], [], []))
                continue
            if component.conflict_score < config.min_conflict_score:
                debug_rows.append(self.debug_record(
                    component, seq_name, frame_id, stage, cls_id, config,
                    "safe_keep_old", False, [], "low_conflict_score", "", np.asarray([]), [], [], []))
                continue

            component_deltas = []
            component_modified = []
            component_routes = []
            component_alphas = []
            component_flow_conf = []
            component_flow_res = []
            dominant = "safe_keep_old"
            competing_by_row = self.competing_track_counts(base)

            for row in component.track_rows:
                if len(modified_rows) >= min(config.max_modified_rows_per_frame, self.max_rows_global):
                    component_routes.append("max_modified_rows_per_frame")
                    continue
                route = self.router.route(
                    config,
                    base[row],
                    component.row_features.get(row, {}),
                    component.conflict_score,
                    competing_by_row[row] if row < len(competing_by_row) else 0,
                    det_scores,
                    tracks[row],
                )
                selected = self.apply_expert_mode(route.get("selected_expert", "safe_keep_old"), config.expert_mode)
                route["selected_expert"] = selected
                if selected == "safe_keep_old":
                    route["keep_old_stable"] = True

                delta = self.registry.get(selected, self.safe_delta)(base[row], expert[row], route, config)
                self.set_track_debug(tracks[row], route, delta)
                component_routes.append(route.get("routing_reason", ""))
                component_alphas.append(float(route.get("alpha", 0.0)))
                component_flow_conf.append(float(route.get("flow_conf", 0.0)))
                component_flow_res.append(float(route.get("residual_magnitude", 0.0)))
                dominant = self.dominant_expert(dominant, selected)

                if route.get("keep_old_stable", True):
                    continue
                finite_cols = [int(col) for col in range(delta.shape[0]) if np.isfinite(delta[col])]
                if not finite_cols:
                    continue
                refined[row, finite_cols] = refined[row, finite_cols] + delta[finite_cols]
                component_deltas.append(delta[finite_cols])
                component_modified.append(row)
                modified_rows.add(row)

            refined = np.clip(refined, 0.0, 1.0)
            flat_delta = np.concatenate(component_deltas) if component_deltas else np.asarray([])
            debug_rows.append(self.debug_record(
                component, seq_name, frame_id, stage, cls_id, config,
                dominant, bool(component_modified), component_modified,
                "" if component_modified else "safe_keep_old_or_no_delta",
                "; ".join(sorted(set(r for r in component_routes if r)))[:500],
                flat_delta, component_alphas, component_flow_conf, component_flow_res))

        self.write_debug(debug_rows)
        return refined, debug_rows

    @staticmethod
    def safe_delta(base_row, expert_row, route, config):
        return np.zeros_like(np.asarray(base_row, dtype=float))

    @staticmethod
    def reference_delta(base_row, expert_row, route, config):
        base = np.asarray(base_row, dtype=float)
        expert = np.asarray(expert_row, dtype=float)
        if base.size == 0 or expert.shape != base.shape:
            return np.zeros_like(base)
        alpha = float(route.get("alpha", 0.0))
        cap = abs(float(route.get("delta_cap", config.max_delta)))
        raw = expert - base
        if route.get("selected_expert") == "conflict_residual":
            raw = raw * 1.10
        delta = np.clip(alpha * raw, -cap, cap)

        # If the reference expert is identical to the base row, keep a tiny
        # base-top1 stabilizer only for very high-conflict rows. This keeps the
        # expert meaningful without inventing a new motion model.
        if np.linalg.norm(delta[np.isfinite(delta)]) <= 1e-12:
            finite = np.isfinite(base)
            if np.any(finite) and float(route.get("conflict_strength", 0.0)) >= 0.65:
                top1 = int(np.argmin(np.where(finite, base, np.inf)))
                delta[top1] = -min(cap, 0.25 * cap * alpha)
        return delta

    def debug_record(self, component, seq, frame, stage, cls_id, config,
                     selected_expert, modified, modified_rows, skip_reason,
                     route_reason, delta, alphas, flow_confs, flow_residuals):
        if component is None:
            component_id = -1
            rows = []
            dets = []
            gaps = {}
            conflict_score = 0.0
            competing = 0
            close_count = 0
        else:
            component_id = component.subgraph_id
            rows = component.track_rows
            dets = component.det_cols
            gaps = component.top_gap_stats or {}
            conflict_score = component.conflict_score
            competing = component.competing_tracks
            close_count = component.close_candidate_count
        finite = delta[np.isfinite(delta)] if delta is not None and delta.size else np.asarray([])
        return {
            "seq": seq or "",
            "frame": int(frame),
            "stage": stage,
            "cls_id": int(cls_id),
            "component_id": int(component_id),
            "track_rows": "|".join(str(row) for row in rows),
            "det_cols": "|".join(str(det) for det in dets),
            "row_count": len(rows),
            "det_count": len(dets),
            "conflict_score": float(conflict_score),
            "top_gap_min": float(gaps.get("min", 0.0)),
            "top_gap_mean": float(gaps.get("mean", 0.0)),
            "top_gap_max": float(gaps.get("max", 0.0)),
            "competing_tracks": int(competing),
            "close_candidate_count": int(close_count),
            "selected_expert": selected_expert,
            "modified": int(bool(modified)),
            "modified_rows": "|".join(str(row) for row in sorted(set(modified_rows))),
            "skip_reason": skip_reason,
            "route_reason": route_reason,
            "stage_enabled": int(bool(config.enabled)),
            "stage_alpha": float(config.base_alpha),
            "stage_max_delta": float(config.max_delta),
            "stage_min_conflict": float(config.min_conflict_score),
            "stage_min_det_score": float(config.min_det_score),
            "stage_safe_bias": config.safe_bias,
            "delta_norm": float(np.linalg.norm(finite)) if finite.size else 0.0,
            "delta_min": float(np.min(finite)) if finite.size else 0.0,
            "delta_max": float(np.max(finite)) if finite.size else 0.0,
            "mean_alpha": float(np.mean(alphas)) if alphas else 0.0,
            "max_alpha": float(np.max(alphas)) if alphas else 0.0,
            "flow_conf_mean": float(np.mean(flow_confs)) if flow_confs else 0.0,
            "flow_residual_mean": float(np.mean(flow_residuals)) if flow_residuals else 0.0,
        }

    def write_debug(self, rows):
        if not (self.debug and self.debug_file and rows):
            return
        parent = os.path.dirname(self.debug_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        exists = os.path.isfile(self.debug_file) and os.path.getsize(self.debug_file) > 0
        with open(self.debug_file, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in self.FIELDNAMES})

    def build_stage_configs(self, opt):
        global_min_score = float(getattr(opt, "stage_aware_min_det_score", 0.25))
        return {
            "first": StageConfig(
                stage_name="first",
                enabled=bool(getattr(opt, "stage_aware_enable_first", True)),
                base_alpha=float(getattr(opt, "stage_aware_first_alpha", 0.30)),
                max_delta=float(getattr(opt, "stage_aware_first_max_delta", 0.15)),
                min_conflict_score=float(getattr(opt, "stage_aware_first_min_conflict", 0.20)),
                min_det_score=global_min_score,
                max_modified_rows_per_frame=int(getattr(opt, "stage_aware_max_modified_rows_per_frame", 64)),
                expert_mode=str(getattr(opt, "stage_aware_expert_mode", "full")),
                allow_flow_feature=bool(getattr(opt, "stage_aware_use_flow_cue", False)),
                safe_bias=str(getattr(opt, "stage_aware_safe_bias", "normal")),
            ),
            "second": StageConfig(
                stage_name="second",
                enabled=bool(getattr(opt, "stage_aware_enable_second", False)),
                base_alpha=float(getattr(opt, "stage_aware_second_alpha", 0.10)),
                max_delta=float(getattr(opt, "stage_aware_second_max_delta", 0.05)),
                min_conflict_score=float(getattr(opt, "stage_aware_second_min_conflict", 0.40)),
                min_det_score=max(global_min_score, 0.30),
                max_modified_rows_per_frame=int(getattr(opt, "stage_aware_max_modified_rows_per_frame", 64)),
                expert_mode=str(getattr(opt, "stage_aware_expert_mode", "full")),
                allow_flow_feature=bool(getattr(opt, "stage_aware_use_flow_cue", False)),
                safe_bias="high",
            ),
            "unconfirmed": StageConfig(
                stage_name="unconfirmed",
                enabled=bool(getattr(opt, "stage_aware_enable_unconfirmed", False)),
                base_alpha=float(getattr(opt, "stage_aware_unconfirmed_alpha", 0.05)),
                max_delta=float(getattr(opt, "stage_aware_unconfirmed_max_delta", 0.03)),
                min_conflict_score=float(getattr(opt, "stage_aware_unconfirmed_min_conflict", 0.60)),
                min_det_score=max(global_min_score, 0.35),
                max_modified_rows_per_frame=int(getattr(opt, "stage_aware_max_modified_rows_per_frame", 64)),
                expert_mode=str(getattr(opt, "stage_aware_expert_mode", "full")),
                allow_flow_feature=bool(getattr(opt, "stage_aware_use_flow_cue", False)),
                safe_bias="very_high",
            ),
        }

    @staticmethod
    def parse_enabled_stages(text):
        return set(part.strip() for part in str(text).split(",") if part.strip())

    @staticmethod
    def apply_expert_mode(selected, mode):
        if mode == "safe_only":
            return "safe_keep_old"
        if mode == "global_only" and selected != "conflict_global":
            return "safe_keep_old"
        if mode == "residual_only" and selected != "conflict_residual":
            return "safe_keep_old"
        return selected

    @staticmethod
    def dominant_expert(current, selected):
        order = {"safe_keep_old": 0, "kf_consistency": 1, "conflict_global": 2, "conflict_residual": 3}
        return selected if order.get(selected, 0) >= order.get(current, 0) else current

    @staticmethod
    def competing_track_counts(cost_matrix):
        cost = np.asarray(cost_matrix, dtype=float)
        if cost.size == 0 or cost.shape[1] == 0:
            return np.zeros((cost.shape[0] if cost.ndim == 2 else 0,), dtype=int)
        safe = np.where(np.isfinite(cost), cost, np.inf)
        top_det = np.argmin(safe, axis=1)
        counts = {}
        for row, det in enumerate(top_det):
            if np.isfinite(safe[row, det]):
                counts[int(det)] = counts.get(int(det), 0) + 1
        return np.asarray([counts.get(int(det), 0) for det in top_det], dtype=int)

    @staticmethod
    def reset_track_debug(tracks):
        for track in tracks:
            track.stage_aware_selected_expert = "safe_keep_old"
            track.stage_aware_routing_reason = ""
            track.stage_aware_enabled = False
            track.stage_aware_alpha = 0.0
            track.stage_aware_delta_norm = 0.0

    @staticmethod
    def set_track_debug(track, route, delta):
        finite = delta[np.isfinite(delta)] if delta is not None and delta.size else np.asarray([])
        track.stage_aware_selected_expert = route.get("selected_expert", "safe_keep_old")
        track.stage_aware_routing_reason = route.get("routing_reason", "")
        track.stage_aware_enabled = not bool(route.get("keep_old_stable", True))
        track.stage_aware_alpha = float(route.get("alpha", 0.0))
        track.stage_aware_delta_norm = float(np.linalg.norm(finite)) if finite.size else 0.0
