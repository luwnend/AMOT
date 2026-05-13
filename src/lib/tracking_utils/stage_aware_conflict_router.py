from dataclasses import dataclass

import numpy as np


@dataclass
class StageConfig:
    stage_name: str
    enabled: bool = False
    base_alpha: float = 0.10
    max_delta: float = 0.05
    min_conflict_score: float = 0.25
    min_det_score: float = 0.25
    max_modified_rows_per_frame: int = 32
    expert_mode: str = "full"
    allow_flow_feature: bool = False
    safe_bias: str = "high"


class StageAwareConflictRouter(object):
    """Rule-based top-1 router for stage-aware Conflict-MoE cost refinement."""

    def __init__(self, opt=None):
        self.opt = opt
        self.default_min_det_score = float(getattr(opt, "stage_aware_min_det_score", 0.25))
        self.safe_bias = str(getattr(opt, "stage_aware_safe_bias", "normal"))
        self.use_flow_cue = bool(getattr(opt, "stage_aware_use_flow_cue", False))

    def route(self, stage_config, row_cost, row_features, component_conflict_score,
              competing_tracks, det_scores, track):
        stats = self.row_stats(row_cost)
        close_count = int(row_features.get("close_candidate_count", stats["close_count"]))
        gap = float(row_features.get("top1_top2_gap", stats["gap"]))
        top1 = int(row_features.get("top1_det", stats["top1"]))
        det_score = self.det_score(det_scores, top1)
        flow = self.flow_features(track)

        if not stage_config.enabled:
            return self.safe(stage_config, "stage disabled", stats, det_score, flow)
        if component_conflict_score < stage_config.min_conflict_score:
            return self.safe(stage_config, "component conflict below stage threshold", stats, det_score, flow)
        if det_score < stage_config.min_det_score:
            return self.safe(stage_config, "detection score below stage threshold", stats, det_score, flow)

        high_conflict = (
            gap <= self.stage_gap_threshold(stage_config) or
            close_count >= self.stage_close_threshold(stage_config) or
            competing_tracks >= self.stage_competing_threshold(stage_config)
        )
        if not high_conflict:
            return self.safe(stage_config, "row not high-conflict for stage", stats, det_score, flow)

        mode = stage_config.expert_mode
        if mode == "safe_only":
            return self.safe(stage_config, "expert_mode=safe_only", stats, det_score, flow)

        flow_boost = self.flow_boost(stage_config, flow)
        residual_mag = float(flow.get("residual_magnitude", 0.0))
        direction = float(flow.get("direction_consistency", 0.0))
        flow_expert = flow.get("flow_expert", "")

        if mode == "global_only":
            selected = "conflict_global"
        elif mode == "residual_only":
            selected = "conflict_residual"
        elif close_count >= 3 or competing_tracks >= 3:
            selected = "conflict_global"
        elif residual_mag >= 0.35 and direction >= 0.45 and flow_expert in ("residual_flow", "kf", ""):
            selected = "conflict_residual"
        else:
            selected = "conflict_global"

        if stage_config.stage_name in ("second", "unconfirmed") and selected == "conflict_residual":
            # Later stages are fragile; keep local residual interventions rarer.
            if residual_mag < 0.60 or direction < 0.55:
                selected = "conflict_global"

        conflict_strength = max(
            float(component_conflict_score),
            self.gap_score(gap, stage_config),
            min(1.0, max(0, close_count - 1) / 4.0),
            min(1.0, max(0, competing_tracks - 1) / 4.0),
        )
        stage_scale = self.stage_scale(stage_config.stage_name)
        alpha = stage_config.base_alpha * conflict_strength * stage_scale * flow_boost
        alpha = max(0.0, min(float(stage_config.base_alpha), alpha))

        if alpha <= 1e-12:
            return self.safe(stage_config, "alpha zero after stage scaling", stats, det_score, flow)

        return {
            "selected_expert": selected,
            "keep_old_stable": False,
            "alpha": float(alpha),
            "delta_cap": float(stage_config.max_delta),
            "routing_reason": "stage={} high_conflict gap={:.4f} close={} competing={} flow_boost={:.3f}".format(
                stage_config.stage_name, gap, close_count, competing_tracks, flow_boost),
            "stage_config_used": stage_config.stage_name,
            "stage_safe_bias": stage_config.safe_bias,
            "component_conflict_score": float(component_conflict_score),
            "conflict_strength": float(conflict_strength),
            "top1_top2_gap": gap,
            "close_candidate_count": close_count,
            "competing_tracks": int(competing_tracks),
            "det_score": float(det_score),
            "flow_conf": float(flow.get("flow_conf", 0.0)),
            "flow_expert": flow_expert,
            "residual_magnitude": residual_mag,
            "direction_consistency": direction,
            "stopped_by_safe": False,
        }

    def safe(self, stage_config, reason, stats, det_score, flow):
        return {
            "selected_expert": "safe_keep_old",
            "keep_old_stable": True,
            "alpha": 0.0,
            "delta_cap": float(stage_config.max_delta),
            "routing_reason": reason,
            "stage_config_used": stage_config.stage_name,
            "stage_safe_bias": stage_config.safe_bias,
            "component_conflict_score": 0.0,
            "conflict_strength": 0.0,
            "top1_top2_gap": float(stats["gap"]),
            "close_candidate_count": int(stats["close_count"]),
            "competing_tracks": 0,
            "det_score": float(det_score),
            "flow_conf": float(flow.get("flow_conf", 0.0)),
            "flow_expert": flow.get("flow_expert", ""),
            "residual_magnitude": float(flow.get("residual_magnitude", 0.0)),
            "direction_consistency": float(flow.get("direction_consistency", 0.0)),
            "stopped_by_safe": True,
        }

    @staticmethod
    def row_stats(row):
        arr = np.asarray(row, dtype=float)
        finite = np.isfinite(arr)
        if arr.size == 0 or not np.any(finite):
            return {"top1": -1, "top2": -1, "gap": 0.0, "close_count": 0}
        safe = np.where(finite, arr, np.inf)
        order = np.argsort(safe)
        top1 = int(order[0])
        top2 = int(order[1]) if len(order) > 1 and np.isfinite(safe[order[1]]) else -1
        gap = float(safe[top2] - safe[top1]) if top2 >= 0 else 0.0
        close_count = int(np.sum(safe <= min(1.0, safe[top1] + 0.03)))
        return {"top1": top1, "top2": top2, "gap": max(0.0, gap), "close_count": close_count}

    @staticmethod
    def det_score(det_scores, det_idx):
        if det_idx < 0 or det_idx >= len(det_scores):
            return 0.0
        return float(det_scores[det_idx])

    @staticmethod
    def flow_features(track):
        debug = getattr(track, "flow_moe_debug", {}) or {}
        scores = debug.get("routing_scores", {}) if isinstance(debug.get("routing_scores", {}), dict) else {}
        return {
            "flow_expert": getattr(track, "flow_moe_expert", ""),
            "flow_conf": float(getattr(track, "flow_moe_conf", 0.0)),
            "residual_magnitude": float(debug.get("residual_magnitude", scores.get("residual_gain", 0.0))),
            "direction_consistency": float(debug.get("direction_consistency", 0.0)),
        }

    def flow_boost(self, stage_config, flow):
        if not (stage_config.allow_flow_feature and self.use_flow_cue):
            return 1.0
        conf = float(flow.get("flow_conf", 0.0))
        direction = float(flow.get("direction_consistency", 0.0))
        residual = float(flow.get("residual_magnitude", 0.0))
        if conf <= 0.0:
            return 0.85
        if direction < 0.35 and residual > 0.50:
            return 0.75
        return max(0.75, min(1.15, 0.90 + 0.25 * conf))

    @staticmethod
    def stage_scale(stage_name):
        if stage_name == "first":
            return 1.0
        if stage_name == "second":
            return 0.75
        if stage_name == "unconfirmed":
            return 0.50
        return 0.75

    @staticmethod
    def gap_score(gap, stage_config):
        threshold = StageAwareConflictRouter.stage_gap_threshold(stage_config)
        return max(0.0, min(1.0, (threshold - float(gap)) / max(threshold, 1e-12)))

    @staticmethod
    def stage_gap_threshold(stage_config):
        if stage_config.safe_bias == "very_high":
            return 0.020
        if stage_config.safe_bias == "high":
            return 0.030
        return 0.050

    @staticmethod
    def stage_close_threshold(stage_config):
        return 3 if stage_config.safe_bias in ("high", "very_high") else 2

    @staticmethod
    def stage_competing_threshold(stage_config):
        return 3 if stage_config.safe_bias in ("high", "very_high") else 2
