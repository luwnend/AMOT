class FlowRouter(object):
    """Score-based router for Flow-MoE-AMOT v1.5.

    Affine and homography compete as global motion experts. Residual flow is
    treated as a local correction benefit on top of the best global expert,
    rather than as an unrelated absolute model score.
    """

    def __init__(self, opt=None):
        self.mode = getattr(opt, "flow_router_mode", "score_top1")
        self.route_threshold = float(getattr(opt, "flow_moe_route_threshold", 0.35))
        self.min_top_gap = float(getattr(opt, "flow_moe_min_top_gap", 0.05))
        self.residual_gain_threshold = float(getattr(opt, "flow_moe_residual_gain_threshold", 0.12))
        self.aff_w_inlier = float(getattr(opt, "flow_moe_aff_w_inlier", 0.55))
        self.aff_w_coverage = float(getattr(opt, "flow_moe_aff_w_coverage", 0.35))
        self.aff_w_residual = float(getattr(opt, "flow_moe_aff_w_residual", 0.25))
        self.homo_w_inlier = float(getattr(opt, "flow_moe_homo_w_inlier", 0.50))
        self.homo_w_coverage = float(getattr(opt, "flow_moe_homo_w_coverage", 0.40))
        self.homo_w_residual = float(getattr(opt, "flow_moe_homo_w_residual", 0.30))
        self.res_w_mag = float(getattr(opt, "flow_moe_res_w_mag", 0.35))
        self.res_w_dir = float(getattr(opt, "flow_moe_res_w_dir", 0.45))
        self.res_w_dynamic = float(getattr(opt, "flow_moe_res_w_dynamic", 0.30))
        self.residual_norm_scale = float(getattr(opt, "flow_moe_residual_norm_scale", 12.0))
        self.local_residual_norm_scale = float(getattr(opt, "flow_moe_local_residual_norm_scale", 10.0))

    def select(self, features, forced_expert=None):
        scores = self.scores(features)
        if forced_expert:
            return self._forced_route(forced_expert, scores)

        global_experts = ["affine_lk_gmc", "homography"]
        global_ranked = sorted(global_experts, key=lambda name: scores[name], reverse=True)
        best_global = global_ranked[0]
        second_global = global_ranked[1]
        best_global_score = scores[best_global]
        global_gap = best_global_score - scores[second_global]

        if best_global_score < self.route_threshold:
            return self._kf_route(
                scores,
                "best global motion expert below route threshold",
                "max_score={:.4f}<threshold={:.4f}".format(best_global_score, self.route_threshold),
            )
        if global_gap < self.min_top_gap:
            return self._kf_route(
                scores,
                "global expert decision is ambiguous",
                "top1_top2_gap={:.4f}<min_gap={:.4f}".format(global_gap, self.min_top_gap),
            )

        residual_gain = scores["residual_gain"]
        if residual_gain >= self.residual_gain_threshold:
            return self._expert_route(
                "residual_flow",
                scores,
                "local residual gain {:.4f} corrects {}".format(residual_gain, best_global),
                "residual",
            )

        return self._expert_route(
            best_global,
            scores,
            "{} is reliable global top-1; residual gain {:.4f} below {:.4f}".format(
                best_global, residual_gain, self.residual_gain_threshold),
            "affine" if best_global == "affine_lk_gmc" else "homography",
        )

    def scores(self, features):
        g_res_norm = self._norm(features.get("g_residual_p90", 0.0), self.residual_norm_scale)
        h_res_norm = self._norm(features.get("h_residual_p90", 0.0), self.residual_norm_scale)
        local_res_norm = self._norm(features.get("residual_magnitude", 0.0), self.local_residual_norm_scale)
        dynamic_penalty = self._dynamic_penalty(features)
        s_aff = (
            self.aff_w_inlier * float(features.get("g_inlier_ratio", 0.0)) +
            self.aff_w_coverage * float(features.get("g_spatial_coverage", 0.0)) -
            self.aff_w_residual * g_res_norm
        )
        s_homo = (
            self.homo_w_inlier * float(features.get("h_inlier_ratio", 0.0)) +
            self.homo_w_coverage * float(features.get("h_spatial_coverage", 0.0)) -
            self.homo_w_residual * h_res_norm
        )
        residual_gain = (
            self.res_w_mag * local_res_norm +
            self.res_w_dir * float(features.get("direction_consistency", 0.0)) -
            self.res_w_dynamic * dynamic_penalty
        )
        # Diagnostic score only: residual is selected by gain threshold after
        # the global expert is reliable, not by raw absolute competition.
        s_res = max(s_aff, s_homo) + residual_gain
        ranked = sorted(
            [("affine_lk_gmc", s_aff), ("homography", s_homo), ("residual_flow", s_res)],
            key=lambda item: item[1],
            reverse=True,
        )
        return {
            "affine_lk_gmc": s_aff,
            "homography": s_homo,
            "residual_flow": s_res,
            "residual_gain": residual_gain,
            "max_score": ranked[0][1],
            "top1_top2_gap": ranked[0][1] - ranked[1][1],
            "global_top1_top2_gap": abs(s_aff - s_homo),
            "raw_top1": ranked[0][0],
            "raw_top2": ranked[1][0],
            "dynamic_penalty": dynamic_penalty,
        }

    def _expert_route(self, expert, scores, reason, prior_type):
        return {
            "selected_expert": expert,
            "routing_reason": reason,
            "selected_prior_type": prior_type,
            "expert_conf": scores.get(expert, 0.0),
            "routing_scores": scores,
            "fallback_reason": "",
            "fallback_flag": False,
            "max_score": scores["max_score"],
            "top1_top2_gap": scores["top1_top2_gap"],
        }

    def _kf_route(self, scores, reason, fallback_reason):
        return {
            "selected_expert": "kf",
            "routing_reason": reason,
            "selected_prior_type": "kf",
            "expert_conf": 0.0,
            "routing_scores": scores,
            "fallback_reason": fallback_reason,
            "fallback_flag": True,
            "max_score": scores["max_score"],
            "top1_top2_gap": scores["top1_top2_gap"],
        }

    def _forced_route(self, expert, scores):
        prior_type = {
            "affine_lk_gmc": "affine",
            "homography": "homography",
            "residual_flow": "residual",
            "kf": "kf",
        }.get(expert, "kf")
        return {
            "selected_expert": expert if expert in ("affine_lk_gmc", "homography", "residual_flow") else "kf",
            "routing_reason": "forced expert sanity test",
            "selected_prior_type": prior_type,
            "expert_conf": scores.get(expert, 0.0),
            "routing_scores": scores,
            "fallback_reason": "",
            "fallback_flag": expert == "kf",
            "max_score": scores["max_score"],
            "top1_top2_gap": scores["top1_top2_gap"],
        }

    @staticmethod
    def _norm(value, scale):
        return max(0.0, min(1.0, float(value) / max(float(scale), 1e-6)))

    @staticmethod
    def _dynamic_penalty(features):
        crowd = max(0.0, min(1.0, float(features.get("detection_density", 0.0)) / 10.0))
        overlap = max(0.0, min(1.0, float(features.get("foreground_overlap_ratio", 0.0)) / 0.35))
        local_bad = 1.0 - max(0.0, min(1.0, float(features.get("local_spatial_sanity", 0.0))))
        return max(0.0, min(1.0, 0.35 * crowd + 0.35 * overlap + 0.30 * local_bad))
