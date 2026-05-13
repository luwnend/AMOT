import numpy as np


class ConflictMoEExperts(object):
    """Candidate-level cost correction experts for assignment conflicts."""

    def __init__(self, opt=None):
        self.max_delta = float(getattr(opt, "conflict_cost_max_delta",
                                       getattr(opt, "conflict_moe_max_delta", 0.25)))
        self.min_delta = float(getattr(opt, "conflict_moe_min_delta", -abs(self.max_delta)))
        self.max_alpha = float(getattr(opt, "conflict_cost_base_alpha",
                                       getattr(opt, "conflict_moe_max_alpha", 0.85)))
        self.top1_bonus = float(getattr(opt, "conflict_moe_top1_bonus", 0.035))
        self.use_delta_shaping = bool(getattr(opt, "use_conflict_delta_shaping", False))
        self.shape_strength = float(getattr(opt, "conflict_delta_shape_strength", 0.0))
        self.old_top1_push = float(getattr(opt, "conflict_delta_shape_old_top1_push", 0.0))
        self.low_leverage_scale = float(getattr(opt, "conflict_delta_shape_low_leverage_scale", 1.0))
        self.shape_max_delta = float(getattr(opt, "conflict_delta_shape_max_delta", self.max_delta))

    def delta_cost(self, selected_expert, base_row, expert_row, route):
        base = np.asarray(base_row, dtype=float)
        expert = np.asarray(expert_row, dtype=float)
        if selected_expert == "safe_keep_old" or base.size == 0 or expert.size != base.size:
            return np.zeros_like(base), {
                "delta_norm": 0.0,
                "delta_norm_before": 0.0,
                "delta_norm_after": 0.0,
                "delta_min": 0.0,
                "delta_max": 0.0,
                "expert_top1_det": -1,
                "base_top1_det": -1,
                "leverage_score": 0.0,
                "confidence_scale": 0.0,
                "max_delta_clip_applied": 0,
            }

        conf = max(0.0, min(1.0, float(route.get("expert_conf", 0.0))))
        ambiguity = max(0.0, min(1.0, float(route.get("ambiguity_score", 0.0))))
        alpha = self.max_alpha * conf * ambiguity
        delta = alpha * (expert - base)

        finite = np.isfinite(expert)
        base_top1 = -1
        expert_top1 = -1
        if np.any(np.isfinite(base)):
            base_top1 = int(np.nanargmin(np.where(np.isfinite(base), base, np.inf)))
        if np.any(finite):
            expert_top1 = int(np.nanargmin(np.where(finite, expert, np.inf)))
            bonus = self.top1_bonus * ambiguity * conf
            if selected_expert == "local_residual":
                bonus *= 1.25
            delta[expert_top1] -= bonus

        delta_norm_before = float(np.linalg.norm(delta[np.isfinite(delta)])) if np.any(np.isfinite(delta)) else 0.0
        leverage_score = self._leverage_score(base, route)
        confidence_scale = conf
        clip_applied = 0
        if self.use_delta_shaping and self.shape_strength > 0.0:
            shaped = delta.copy()
            high_leverage = leverage_score >= 0.35
            if high_leverage:
                scale = 1.0 + self.shape_strength * leverage_score * max(confidence_scale, 0.25)
            else:
                scale = self.low_leverage_scale
            shaped = shaped * scale
            if high_leverage and base_top1 >= 0 and expert_top1 >= 0 and expert_top1 != base_top1:
                push = self.old_top1_push * self.shape_strength * leverage_score * max(confidence_scale, 0.25)
                shaped[base_top1] += push
            shaped = self._negative_protection(shaped, delta, leverage_score, confidence_scale)
            clip_limit = max(abs(self.shape_max_delta), 1e-12)
            clipped = np.clip(shaped, -clip_limit, clip_limit)
            clip_applied = int(np.any(np.abs(shaped - clipped) > 1e-12))
            delta = clipped

        delta = np.clip(delta, self.min_delta, self.max_delta)
        return delta, {
            "delta_norm": float(np.linalg.norm(delta[np.isfinite(delta)])) if np.any(np.isfinite(delta)) else 0.0,
            "delta_norm_before": delta_norm_before,
            "delta_norm_after": float(np.linalg.norm(delta[np.isfinite(delta)])) if np.any(np.isfinite(delta)) else 0.0,
            "delta_min": float(np.min(delta[np.isfinite(delta)])) if np.any(np.isfinite(delta)) else 0.0,
            "delta_max": float(np.max(delta[np.isfinite(delta)])) if np.any(np.isfinite(delta)) else 0.0,
            "expert_top1_det": expert_top1,
            "base_top1_det": base_top1,
            "alpha": float(alpha),
            "leverage_score": float(leverage_score),
            "confidence_scale": float(confidence_scale),
            "max_delta_clip_applied": clip_applied,
        }

    def _leverage_score(self, base, route):
        finite = np.isfinite(base)
        if not np.any(finite):
            return 0.0
        safe = np.where(finite, base, np.inf)
        order = np.argsort(safe)
        top1 = float(safe[order[0]])
        top2 = float(safe[order[1]]) if len(order) > 1 else top1 + 0.05
        gap = max(0.0, top2 - top1)
        gap_score = max(0.0, min(1.0, (0.20 - gap) / 0.20))
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        competing_score = min(1.0, max(0, competing - 1) / 3.0)
        close_score = min(1.0, max(0, close_count - 1) / 4.0)
        ambiguity = max(0.0, min(1.0, float(route.get("ambiguity_score", 0.0))))
        return max(gap_score, 0.75 * competing_score, 0.65 * close_score, 0.35 * ambiguity)

    def _negative_protection(self, shaped, original, leverage_score, confidence_scale):
        if leverage_score >= 0.25 and confidence_scale >= 0.25:
            return shaped
        # Low-leverage rows caused many top1-only/no-effect changes; keep their
        # direction but damp excessive amplification.
        return 0.5 * shaped + 0.5 * original
