import numpy as np


class ConflictSafetyVerifier(object):
    """Safety checks for local reassignment proposals."""

    def __init__(self, opt=None):
        self.safe_mode = str(getattr(opt, "conflict_refiner_safe_mode", "strict"))
        self.min_cost_gain = float(getattr(opt, "conflict_refiner_min_cost_gain", 0.001))
        self.protect_high_confidence = bool(getattr(opt, "conflict_refiner_protect_high_confidence", True))
        self.max_changes_per_frame = int(getattr(opt, "conflict_refiner_max_changes_per_frame", 4))
        self.high_conf_score = float(getattr(opt, "conflict_refiner_high_conf_score", 0.65))
        self.high_conf_cost = float(getattr(opt, "conflict_refiner_high_conf_cost", 0.25))
        self.disable_safety = bool(getattr(opt, "conflict_refiner_disable_safety", False))

    def verify(self, subgraph, old_matches, new_matches, local_final_cost,
               tracks, detections, expert_conf, frame_changes_used):
        changed = self.changed_assignment_count(old_matches, new_matches)
        old_cost = self.assignment_cost(old_matches, subgraph, local_final_cost)
        new_cost = self.assignment_cost(new_matches, subgraph, local_final_cost)
        cost_gain = float(old_cost - new_cost)

        if changed == 0:
            return False, "no_assignment_change", cost_gain, changed
        if self.disable_safety:
            return True, "", cost_gain, changed
        if self.safe_mode == "all_safe":
            return False, "all_safe_mode", cost_gain, changed
        if subgraph.skip_reason:
            return False, subgraph.skip_reason, cost_gain, changed
        if frame_changes_used + changed > self.max_changes_per_frame:
            return False, "max_changes_per_frame", cost_gain, changed
        if not self._expert_conf_ok(expert_conf):
            return False, "expert_conf_too_low", cost_gain, changed
        if not self._confirmed_match_count_ok(old_matches, new_matches, tracks):
            return False, "confirmed_match_count_drop", cost_gain, changed
        if self.safe_mode == "strict" and len(new_matches) != len(old_matches):
            return False, "strict_match_count_change", cost_gain, changed
        if self.protect_high_confidence and self._breaks_high_confidence_old_match(
                old_matches, new_matches, subgraph, local_final_cost, detections):
            return False, "break_high_confidence_old_match", cost_gain, changed
        if cost_gain + 1e-12 < self.min_cost_gain:
            return False, "insufficient_cost_gain", cost_gain, changed
        return True, "", cost_gain, changed

    def _expert_conf_ok(self, expert_conf):
        if self.safe_mode == "loose":
            return expert_conf >= 0.10
        if self.safe_mode == "normal":
            return expert_conf >= 0.20
        return expert_conf >= 0.35

    @staticmethod
    def assignment_cost(matches, subgraph, local_final_cost):
        row_pos = {row: idx for idx, row in enumerate(subgraph.track_rows)}
        det_pos = {det: idx for idx, det in enumerate(subgraph.det_cols)}
        total = 0.0
        for row, det in matches:
            if row not in row_pos or det not in det_pos:
                continue
            value = float(local_final_cost[row_pos[row], det_pos[det]])
            if not np.isfinite(value):
                return float("inf")
            total += value
        return total

    @staticmethod
    def changed_assignment_count(old_matches, new_matches):
        old_map = {int(row): int(det) for row, det in old_matches}
        new_map = {int(row): int(det) for row, det in new_matches}
        rows = set(old_map.keys()) | set(new_map.keys())
        return sum(1 for row in rows if old_map.get(row, -1) != new_map.get(row, -1))

    @staticmethod
    def _confirmed_match_count_ok(old_matches, new_matches, tracks):
        def confirmed(row):
            if row < 0 or row >= len(tracks):
                return False
            track = tracks[row]
            return int(getattr(track, "state", -1)) == 1

        old_count = sum(1 for row, _ in old_matches if confirmed(int(row)))
        new_count = sum(1 for row, _ in new_matches if confirmed(int(row)))
        return new_count >= old_count

    def _breaks_high_confidence_old_match(self, old_matches, new_matches, subgraph,
                                          local_final_cost, detections):
        new_map = {int(row): int(det) for row, det in new_matches}
        row_pos = {row: idx for idx, row in enumerate(subgraph.track_rows)}
        det_pos = {det: idx for idx, det in enumerate(subgraph.det_cols)}
        for row, det in old_matches:
            row = int(row)
            det = int(det)
            if row not in row_pos or det not in det_pos:
                continue
            if det < 0 or det >= len(detections):
                continue
            det_score = float(getattr(detections[det], "score", 0.0))
            old_cost = float(local_final_cost[row_pos[row], det_pos[det]])
            if det_score >= self.high_conf_score and old_cost <= self.high_conf_cost:
                if new_map.get(row, -1) != det:
                    return True
        return False
