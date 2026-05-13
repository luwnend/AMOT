import numpy as np


class ConflictMoERouter(object):
    """Rule-based router for conflict-level assignment MoE.

    The router decides whether a track row belongs to an ambiguous local
    assignment conflict, then chooses one of three assignment experts:
    global_motion, local_residual, or safe_keep_old.
    """

    def __init__(self, opt=None):
        self.gap_tau = float(getattr(opt, "conflict_cost_tau_gap",
                                     getattr(opt, "conflict_moe_gap_tau", 0.05)))
        self.close_tau = float(getattr(opt, "conflict_cost_close_gap",
                                       getattr(opt, "conflict_moe_close_tau", 0.03)))
        self.min_conf = float(getattr(opt, "conflict_cost_min_expert_conf",
                                      getattr(opt, "conflict_moe_min_conf", 0.20)))
        self.min_expert_gap = float(getattr(opt, "conflict_moe_min_expert_gap", 0.03))
        self.residual_gain_threshold = float(getattr(opt, "conflict_moe_residual_gain_threshold", 0.12))
        self.max_candidates_for_close = int(getattr(opt, "conflict_moe_topk", 5))
        self.use_value_gate = bool(getattr(opt, "use_conflict_value_gate", False))
        self.value_tau_vulnerable_gap = float(getattr(opt, "value_tau_vulnerable_gap", 0.20))
        self.value_tau_expert_conf = float(getattr(opt, "value_tau_expert_conf", 0.35))
        self.value_tau_expert_gap = float(getattr(opt, "value_tau_expert_gap", 0.05))
        self.value_tau_delta_norm = float(getattr(opt, "value_tau_delta_norm", 0.035))
        self.value_tau_residual_mag = float(getattr(opt, "value_tau_residual_mag", 0.35))
        self.value_tau_direction_consistency = float(getattr(opt, "value_tau_direction_consistency", 0.55))
        self.value_enable_no_effect_filter = bool(getattr(opt, "value_enable_no_effect_filter", True))
        self.value_enable_harm_avoidance = bool(getattr(opt, "value_enable_harm_avoidance", True))
        self.use_value_gate_v21 = bool(getattr(opt, "use_conflict_value_gate_v21", False))
        self.value21_hard_min_conf = float(getattr(opt, "value21_hard_min_conf", 0.15))
        self.value21_hard_min_delta = float(getattr(opt, "value21_hard_min_delta", 0.005))
        self.value21_score_threshold = float(getattr(opt, "value21_score_threshold", 0.18))
        self.value21_alpha_min_scale = float(getattr(opt, "value21_alpha_min_scale", 0.35))
        self.value21_alpha_max_scale = float(getattr(opt, "value21_alpha_max_scale", 1.0))
        self.value21_soft_no_effect_penalty = bool(getattr(opt, "value21_enable_soft_no_effect_penalty", True))
        self.value21_soft_harm_penalty = bool(getattr(opt, "value21_enable_soft_harm_penalty", True))

    def route(self, row_cost, competing_count, det_scores, track):
        ambiguity = self.ambiguity(row_cost, competing_count, det_scores)
        debug = getattr(track, "flow_moe_debug", {}) or {}
        flow_expert = getattr(track, "flow_moe_expert", "kf")
        conf = float(getattr(track, "flow_moe_conf", 0.0))
        residual_gain = float(debug.get("routing_scores", {}).get("residual_gain", 0.0)) \
            if isinstance(debug.get("routing_scores", {}), dict) else 0.0
        expert_gap = float(debug.get("top1_top2_gap", 0.0))

        if not ambiguity["ambiguous"]:
            return self._safe(ambiguity, "not ambiguous")
        if flow_expert == "kf" or conf < self.min_conf:
            return self._safe(
                ambiguity,
                "safe expert: motion confidence too low or Flow-MoE selected KF",
                stopped=True,
            )
        if expert_gap < self.min_expert_gap:
            return self._safe(
                ambiguity,
                "safe expert: motion expert score gap too small",
                stopped=True,
            )

        if flow_expert == "residual_flow" and residual_gain >= self.residual_gain_threshold:
            selected = "local_residual"
            reason = "ambiguous conflict with reliable local residual gain"
        elif flow_expert in ("affine_lk_gmc", "homography"):
            selected = "global_motion"
            reason = "ambiguous conflict with reliable global motion expert"
        else:
            return self._safe(ambiguity, "safe expert: unsupported flow expert", stopped=True)

        return {
            "selected_expert": selected,
            "keep_old_stable": False,
            "routing_reason": reason,
            "expert_conf": conf,
            "flow_expert": flow_expert,
            "residual_gain": residual_gain,
            "expert_gap": expert_gap,
            "ambiguity_score": ambiguity["ambiguity_score"],
            "top1_top2_gap": ambiguity["top1_top2_gap"],
            "close_candidate_count": ambiguity["close_candidate_count"],
            "competing_tracks": ambiguity["competing_tracks"],
            "detection_score_gap": ambiguity["detection_score_gap"],
            "stopped_by_safe": False,
        }

    def apply_value_gate(self, route, base_row, expert_row, delta, delta_debug, track=None):
        """V2 value-aware gate.

        V1 answers whether a row is ambiguous. V2 keeps an intervention only
        when the old stable row is vulnerable, the motion expert has a clear
        candidate advantage, and the proposed delta is unlikely to be harmless
        or noisy.
        """
        route = dict(route)
        if not self.use_value_gate:
            route.update(self._value_debug_defaults(final_enabled=not route.get("keep_old_stable", True)))
            return route

        original_expert = route.get("selected_expert", "safe_keep_old")
        value_debug = self._value_debug_defaults(final_enabled=False)
        value_debug["value_original_expert"] = original_expert

        if route.get("keep_old_stable", True):
            value_debug["value_safe_reason"] = route.get("routing_reason", "v1 safe")
            route.update(value_debug)
            return route

        base = np.asarray(base_row, dtype=float)
        expert = np.asarray(expert_row, dtype=float)
        delta_arr = np.asarray(delta, dtype=float)
        if base.size == 0 or expert.size != base.size:
            return self._value_safe(route, value_debug, "value safe: invalid cost row")

        finite_base = np.isfinite(base)
        finite_expert = np.isfinite(expert)
        if not np.any(finite_base) or not np.any(finite_expert):
            return self._value_safe(route, value_debug, "value safe: no finite candidate cost")

        base_order = np.argsort(np.where(finite_base, base, np.inf))
        expert_order = np.argsort(np.where(finite_expert, expert, np.inf))
        base_top1 = int(base_order[0])
        base_top2 = int(base_order[1]) if len(base_order) > 1 else -1
        expert_top1 = int(expert_order[0])
        expert_top2 = int(expert_order[1]) if len(expert_order) > 1 else -1
        base_gap = float(base[base_top2] - base[base_top1]) if base_top2 >= 0 else 0.0
        expert_gap = float(expert[expert_top2] - expert[expert_top1]) if expert_top2 >= 0 else 0.0
        expert_margin_gain = expert_gap - base_gap

        value_debug["value_base_top1_det"] = base_top1
        value_debug["value_expert_top1_det"] = expert_top1
        value_debug["value_base_margin"] = base_gap
        value_debug["value_expert_margin"] = expert_gap
        value_debug["value_expert_margin_gain"] = expert_margin_gain

        vulnerability_pass, vulnerability_reason = self._value_vulnerability(route, base_gap)
        value_debug["value_vulnerability_pass"] = int(vulnerability_pass)

        expert_advantage_pass, advantage_reason = self._value_expert_advantage(
            route, track, base_top1, expert_top1, expert_gap, expert_margin_gain)
        value_debug["value_expert_advantage_pass"] = int(expert_advantage_pass)

        harm_pass, harm_reason, delta_clear = self._value_harm_check(
            route, delta_arr, delta_debug, base_top1, expert_top1)
        value_debug["value_harm_avoidance_pass"] = int(harm_pass)
        value_debug["value_delta_clear"] = int(delta_clear)

        no_effect_pass, no_effect_reason = self._value_no_effect_filter(route, base_gap, base_top1, expert_top1)
        value_debug["value_no_effect_filter_pass"] = int(no_effect_pass)

        if not vulnerability_pass:
            return self._value_safe(route, value_debug, vulnerability_reason)
        if not expert_advantage_pass:
            return self._value_safe(route, value_debug, advantage_reason)
        if not harm_pass:
            return self._value_safe(route, value_debug, harm_reason)
        if not no_effect_pass:
            return self._value_safe(route, value_debug, no_effect_reason)

        value_debug["value_final_enabled"] = 1
        value_debug["value_safe_reason"] = ""
        route["routing_reason"] = route.get("routing_reason", "") + "; value gate pass"
        route.update(value_debug)
        return route

    def apply_value_gate_v21(self, route, base_row, expert_row, delta, delta_debug, track=None):
        """Soft value-aware v2.1 gate.

        Only safety-critical cases are hard-rejected. Other v2 signals become a
        value score that scales the candidate-level delta rather than zeroing it.
        """
        route = dict(route)
        debug = self._value21_debug_defaults()
        debug["value21_original_expert"] = route.get("selected_expert", "safe_keep_old")
        if not self.use_value_gate_v21:
            debug["value21_final_enabled"] = int(not route.get("keep_old_stable", True))
            debug["value21_alpha_scale"] = 1.0 if debug["value21_final_enabled"] else 0.0
            route.update(debug)
            return route

        if route.get("keep_old_stable", True):
            return self._value21_safe(route, debug, route.get("routing_reason", "v1 safe"))

        base = np.asarray(base_row, dtype=float)
        expert = np.asarray(expert_row, dtype=float)
        delta_arr = np.asarray(delta, dtype=float)
        if base.size == 0 or expert.size != base.size or delta_arr.size != base.size:
            return self._value21_safe(route, debug, "value21 hard: invalid cost row")
        finite_base = np.isfinite(base)
        finite_expert = np.isfinite(expert)
        if not np.any(finite_base) or not np.any(finite_expert):
            return self._value21_safe(route, debug, "value21 hard: no finite candidate cost")

        conf = float(route.get("expert_conf", 0.0))
        delta_norm = float(delta_debug.get("delta_norm", 0.0))
        if conf < self.value21_hard_min_conf:
            return self._value21_safe(route, debug, "value21 hard: expert confidence extremely low")
        if delta_norm < self.value21_hard_min_delta:
            return self._value21_safe(route, debug, "value21 hard: delta norm near zero")

        base_order = np.argsort(np.where(finite_base, base, np.inf))
        expert_order = np.argsort(np.where(finite_expert, expert, np.inf))
        base_top1 = int(base_order[0])
        base_top2 = int(base_order[1]) if len(base_order) > 1 else -1
        expert_top1 = int(expert_order[0])
        expert_top2 = int(expert_order[1]) if len(expert_order) > 1 else -1
        base_gap = float(base[base_top2] - base[base_top1]) if base_top2 >= 0 else 0.0
        expert_gap = float(expert[expert_top2] - expert[expert_top1]) if expert_top2 >= 0 else 0.0
        expert_margin_gain = expert_gap - base_gap

        if expert_top1 < 0 or expert_top1 >= len(delta_arr) or delta_arr[expert_top1] >= -1e-4:
            return self._value21_safe(route, debug, "value21 hard: correction direction unclear")

        vulnerability_score = self._score_vulnerability(route, base_gap)
        expert_advantage_score = self._score_expert_advantage(route, track, base_top1, expert_top1, expert_gap, expert_margin_gain)
        conflict_leverage_score = self._score_conflict_leverage(route, base_top1, expert_top1)
        harm_risk_score = self._score_harm_risk(route, delta_arr, delta_debug, base_top1, expert_top1)
        no_effect_risk_score = self._score_no_effect_risk(route, base_gap, base_top1, expert_top1)
        if not self.value21_soft_harm_penalty:
            harm_risk_score = 0.0
        if not self.value21_soft_no_effect_penalty:
            no_effect_risk_score = 0.0

        value_score = (
            0.35 * vulnerability_score +
            0.35 * expert_advantage_score +
            0.30 * conflict_leverage_score -
            0.25 * harm_risk_score -
            0.20 * no_effect_risk_score
        )
        debug.update({
            "value21_vulnerability_score": float(vulnerability_score),
            "value21_expert_advantage_score": float(expert_advantage_score),
            "value21_conflict_leverage_score": float(conflict_leverage_score),
            "value21_harm_risk_score": float(harm_risk_score),
            "value21_no_effect_risk_score": float(no_effect_risk_score),
            "value21_value_score": float(value_score),
            "value21_alpha_base": float(delta_debug.get("alpha", 0.0)),
            "value21_base_top1_det": base_top1,
            "value21_expert_top1_det": expert_top1,
            "value21_expert_margin_gain": float(expert_margin_gain),
        })

        if value_score < self.value21_score_threshold:
            return self._value21_safe(route, debug, "value21 soft: value score below threshold")

        denom = max(1e-12, 1.0 - self.value21_score_threshold)
        normalized = max(0.0, min(1.0, (value_score - self.value21_score_threshold) / denom))
        scale = self.value21_alpha_min_scale + normalized * (self.value21_alpha_max_scale - self.value21_alpha_min_scale)
        scale = max(0.0, min(self.value21_alpha_max_scale, scale))
        debug["value21_alpha_scale"] = float(scale)
        debug["value21_alpha_final"] = float(delta_debug.get("alpha", 0.0)) * float(scale)
        debug["value21_final_enabled"] = 1
        debug["value21_hard_filter_reason"] = ""
        route["routing_reason"] = route.get("routing_reason", "") + "; value21 soft gate pass"
        route.update(debug)
        return route

    def ambiguity(self, row_cost, competing_count, det_scores):
        if row_cost is None or len(row_cost) == 0:
            return {
                "ambiguous": False,
                "ambiguity_score": 0.0,
                "top1_top2_gap": 0.0,
                "close_candidate_count": 0,
                "competing_tracks": 0,
                "detection_score_gap": 0.0,
            }
        costs = np.asarray(row_cost, dtype=float)
        finite = np.isfinite(costs)
        if not np.any(finite):
            return {
                "ambiguous": False,
                "ambiguity_score": 0.0,
                "top1_top2_gap": 0.0,
                "close_candidate_count": 0,
                "competing_tracks": 0,
                "detection_score_gap": 0.0,
            }
        valid_cost = costs[finite]
        valid_scores = np.asarray(det_scores, dtype=float)[finite] if det_scores is not None else np.zeros_like(valid_cost)
        order = np.argsort(valid_cost)
        top1_cost = float(valid_cost[order[0]])
        top2_cost = float(valid_cost[order[1]]) if len(order) > 1 else top1_cost + self.gap_tau
        gap = max(0.0, top2_cost - top1_cost)
        close_count = int(np.sum(valid_cost <= top1_cost + self.close_tau))
        score_gap = 0.0
        if len(order) > 1 and len(valid_scores) == len(valid_cost):
            score_gap = abs(float(valid_scores[order[0]]) - float(valid_scores[order[1]]))

        gap_score = max(0.0, (self.gap_tau - gap) / max(self.gap_tau, 1e-12))
        close_score = min(1.0, max(0, close_count - 1) / max(float(self.max_candidates_for_close - 1), 1.0))
        competition_score = min(1.0, max(0, int(competing_count) - 1) / 3.0)
        det_score_ambiguity = max(0.0, (0.08 - score_gap) / 0.08) if len(order) > 1 else 0.0
        ambiguity_score = max(gap_score, 0.75 * close_score, 0.85 * competition_score, 0.35 * det_score_ambiguity)
        ambiguous = bool(gap < self.gap_tau or close_count > 1 or competing_count > 1)
        return {
            "ambiguous": ambiguous,
            "ambiguity_score": float(ambiguity_score),
            "top1_top2_gap": float(gap),
            "close_candidate_count": close_count,
            "competing_tracks": int(competing_count),
            "detection_score_gap": float(score_gap),
        }

    def _safe(self, ambiguity, reason, stopped=False):
        return {
            "selected_expert": "safe_keep_old",
            "keep_old_stable": True,
            "routing_reason": reason,
            "expert_conf": 0.0,
            "flow_expert": "kf",
            "residual_gain": 0.0,
            "expert_gap": 0.0,
            "ambiguity_score": ambiguity["ambiguity_score"],
            "top1_top2_gap": ambiguity["top1_top2_gap"],
            "close_candidate_count": ambiguity["close_candidate_count"],
            "competing_tracks": ambiguity["competing_tracks"],
            "detection_score_gap": ambiguity["detection_score_gap"],
            "stopped_by_safe": bool(stopped),
        }

    def _value_vulnerability(self, route, base_gap):
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        ambiguity = float(route.get("ambiguity_score", 0.0))
        gap_vulnerable = base_gap <= self.value_tau_vulnerable_gap
        competition_vulnerable = competing >= 2
        close_vulnerable = close_count >= 2 and base_gap <= max(self.value_tau_vulnerable_gap, self.close_tau)
        if gap_vulnerable or competition_vulnerable or close_vulnerable:
            return True, ""
        return False, "value safe: old stable row not vulnerable"

    def _value_expert_advantage(self, route, track, base_top1, expert_top1, expert_margin, expert_margin_gain):
        conf = float(route.get("expert_conf", 0.0))
        route_gap = float(route.get("expert_gap", 0.0))
        selected = route.get("selected_expert", "")
        if conf < self.value_tau_expert_conf:
            return False, "value safe: expert confidence below value threshold"
        if route_gap < self.value_tau_expert_gap:
            return False, "value safe: expert score gap below value threshold"

        if selected == "local_residual":
            debug = getattr(track, "flow_moe_debug", {}) or {}
            residual_mag = float(debug.get("residual_magnitude", 0.0))
            direction = float(debug.get("direction_consistency", 0.0))
            if residual_mag < self.value_tau_residual_mag:
                return False, "value safe: residual magnitude below value threshold"
            if direction < self.value_tau_direction_consistency:
                return False, "value safe: residual direction consistency below value threshold"

        if selected == "global_motion":
            debug = getattr(track, "flow_moe_debug", {}) or {}
            residual_p90 = self._global_residual_p90(debug)
            if residual_p90 > 0.18 and conf < 0.55:
                return False, "value safe: global motion residual too high for confidence"

        if expert_top1 != base_top1:
            min_gain = max(0.015, 0.35 * self.value_tau_expert_gap)
            if expert_margin < self.value_tau_expert_gap and expert_margin_gain < min_gain:
                return False, "value safe: expert candidate margin does not improve old top1"
        return True, ""

    def _value_harm_check(self, route, delta, delta_debug, base_top1, expert_top1):
        if not self.value_enable_harm_avoidance:
            return True, "", True
        finite = np.isfinite(delta)
        if not np.any(finite):
            return False, "value safe: no finite delta", False
        delta_norm = float(delta_debug.get("delta_norm", 0.0))
        delta_min = float(delta_debug.get("delta_min", 0.0))
        if delta_norm < self.value_tau_delta_norm:
            return False, "value safe: delta norm too small", False
        if expert_top1 < 0 or expert_top1 >= len(delta):
            return False, "value safe: missing expert top1 candidate", False
        if delta[expert_top1] >= -0.005:
            return False, "value safe: expert top1 not clearly promoted", False
        delta_clear = abs(delta_min) >= max(0.015, 0.30 * delta_norm)
        if not delta_clear:
            return False, "value safe: delta distribution too diffuse", False
        if expert_top1 != base_top1 and abs(delta[expert_top1]) < 0.5 * self.value_tau_delta_norm:
            return False, "value safe: candidate move correction too weak", False
        return True, "", True

    def _value_no_effect_filter(self, route, base_gap, base_top1, expert_top1):
        if not self.value_enable_no_effect_filter:
            return True, ""
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        ambiguity = float(route.get("ambiguity_score", 0.0))
        conf = float(route.get("expert_conf", 0.0))
        route_gap = float(route.get("expert_gap", 0.0))

        if expert_top1 == base_top1 and base_gap > self.gap_tau:
            return False, "value safe: expert keeps stable top1 with no assignment leverage"
        if competing <= 1 and close_count <= 1:
            return False, "value safe: row has weak conflict leverage"
        if ambiguity >= 0.85 and competing >= 3 and conf < 0.70:
            return False, "value safe: profile resembles high no-effect/top1-only cluster"
        if expert_top1 != base_top1 and route_gap < 1.4 * self.value_tau_expert_gap and conf < 0.60:
            return False, "value safe: candidate move has low assignment-value confidence"
        return True, ""

    def _global_residual_p90(self, debug):
        metrics = debug.get("metrics", {}) if isinstance(debug, dict) else {}
        if not isinstance(metrics, dict):
            metrics = {}
        vals = []
        for key in ("g_residual_p90", "a_residual_p90", "h_residual_p90"):
            if key in debug:
                vals.append(float(debug.get(key, 0.0)))
            if key in metrics:
                vals.append(float(metrics.get(key, 0.0)))
        return min(vals) if vals else 0.0

    def _value_safe(self, route, value_debug, reason):
        route["selected_expert"] = "safe_keep_old"
        route["keep_old_stable"] = True
        route["stopped_by_safe"] = True
        route["routing_reason"] = reason
        value_debug["value_final_enabled"] = 0
        value_debug["value_safe_reason"] = reason
        route.update(value_debug)
        return route

    def _value_debug_defaults(self, final_enabled=False):
        return {
            "value_vulnerability_pass": 0,
            "value_expert_advantage_pass": 0,
            "value_harm_avoidance_pass": 0,
            "value_no_effect_filter_pass": 0,
            "value_final_enabled": int(bool(final_enabled)),
            "value_safe_reason": "",
            "value_original_expert": "",
            "value_base_top1_det": -1,
            "value_expert_top1_det": -1,
            "value_base_margin": 0.0,
            "value_expert_margin": 0.0,
            "value_expert_margin_gain": 0.0,
            "value_delta_clear": 0,
        }

    def _score_vulnerability(self, route, base_gap):
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        gap_score = max(0.0, min(1.0, (self.value_tau_vulnerable_gap - base_gap) / max(self.value_tau_vulnerable_gap, 1e-12)))
        competition_score = min(1.0, max(0, competing - 1) / 3.0)
        close_score = min(1.0, max(0, close_count - 1) / max(float(self.max_candidates_for_close - 1), 1.0))
        return max(gap_score, 0.75 * competition_score, 0.65 * close_score)

    def _score_expert_advantage(self, route, track, base_top1, expert_top1, expert_margin, expert_margin_gain):
        conf_score = max(0.0, min(1.0, float(route.get("expert_conf", 0.0))))
        expert_gap_score = max(0.0, min(1.0, float(route.get("expert_gap", 0.0)) / max(self.value_tau_expert_gap * 4.0, 1e-12)))
        margin_score = 0.5
        if expert_top1 != base_top1:
            margin_score = max(0.0, min(1.0, (expert_margin_gain + 0.05) / 0.20))
        selected = route.get("selected_expert", "")
        cue_score = 0.5
        if selected == "local_residual":
            debug = getattr(track, "flow_moe_debug", {}) or {}
            residual_mag = float(debug.get("residual_magnitude", 0.0))
            direction = float(debug.get("direction_consistency", 0.0))
            mag_score = max(0.0, min(1.0, residual_mag / max(self.value_tau_residual_mag * 3.0, 1e-12)))
            dir_score = max(0.0, min(1.0, direction / max(self.value_tau_direction_consistency, 1e-12)))
            cue_score = 0.5 * mag_score + 0.5 * dir_score
        elif selected == "global_motion":
            debug = getattr(track, "flow_moe_debug", {}) or {}
            residual_p90 = self._global_residual_p90(debug)
            cue_score = max(0.0, min(1.0, 1.0 - residual_p90 / 0.35)) if residual_p90 > 0 else conf_score
        return max(0.0, min(1.0, 0.30 * conf_score + 0.25 * expert_gap_score + 0.25 * margin_score + 0.20 * cue_score))

    def _score_conflict_leverage(self, route, base_top1, expert_top1):
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        move_score = 1.0 if expert_top1 != base_top1 else 0.35
        competing_score = min(1.0, max(0, competing - 1) / 3.0)
        close_score = min(1.0, max(0, close_count - 1) / max(float(self.max_candidates_for_close - 1), 1.0))
        return max(0.0, min(1.0, 0.45 * move_score + 0.35 * competing_score + 0.20 * close_score))

    def _score_harm_risk(self, route, delta, delta_debug, base_top1, expert_top1):
        delta_norm = float(delta_debug.get("delta_norm", 0.0))
        delta_min = abs(float(delta_debug.get("delta_min", 0.0)))
        diffuse = 1.0 - max(0.0, min(1.0, delta_min / max(delta_norm, 1e-12)))
        weak_promotion = max(0.0, min(1.0, (0.02 - abs(float(delta[expert_top1]))) / 0.02))
        low_conf = max(0.0, min(1.0, (0.45 - float(route.get("expert_conf", 0.0))) / 0.45))
        same_top1 = 0.25 if expert_top1 == base_top1 else 0.0
        return max(0.0, min(1.0, 0.35 * diffuse + 0.35 * weak_promotion + 0.20 * low_conf + same_top1))

    def _score_no_effect_risk(self, route, base_gap, base_top1, expert_top1):
        ambiguity = float(route.get("ambiguity_score", 0.0))
        competing = int(route.get("competing_tracks", 0))
        close_count = int(route.get("close_candidate_count", 0))
        conf = float(route.get("expert_conf", 0.0))
        risk = 0.0
        if expert_top1 == base_top1 and base_gap > self.gap_tau:
            risk += 0.45
        if competing <= 1 and close_count <= 1:
            risk += 0.35
        if ambiguity >= 0.85 and competing >= 3 and conf < 0.70:
            risk += 0.35
        if float(route.get("expert_gap", 0.0)) < self.value_tau_expert_gap and conf < 0.60:
            risk += 0.25
        return max(0.0, min(1.0, risk))

    def _value21_safe(self, route, debug, reason):
        route["selected_expert"] = "safe_keep_old"
        route["keep_old_stable"] = True
        route["stopped_by_safe"] = True
        route["routing_reason"] = reason
        debug["value21_final_enabled"] = 0
        debug["value21_alpha_scale"] = 0.0
        debug["value21_alpha_final"] = 0.0
        debug["value21_hard_filter_reason"] = reason
        route.update(debug)
        return route

    def _value21_debug_defaults(self):
        return {
            "value21_vulnerability_score": 0.0,
            "value21_expert_advantage_score": 0.0,
            "value21_conflict_leverage_score": 0.0,
            "value21_harm_risk_score": 0.0,
            "value21_no_effect_risk_score": 0.0,
            "value21_value_score": 0.0,
            "value21_alpha_base": 0.0,
            "value21_alpha_scale": 0.0,
            "value21_alpha_final": 0.0,
            "value21_hard_filter_reason": "",
            "value21_final_enabled": 0,
            "value21_original_expert": "",
            "value21_base_top1_det": -1,
            "value21_expert_top1_det": -1,
            "value21_expert_margin_gain": 0.0,
        }
