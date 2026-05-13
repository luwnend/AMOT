from collections import defaultdict, deque

import numpy as np

from lib.tracking_utils.conflict_types import ConflictSubgraph


class ConflictGraphBuilder(object):
    """Build small high-conflict bipartite components from a cost matrix."""

    def __init__(self, opt=None):
        self.gap_tau = float(getattr(
            opt, "conflict_cost_tau_gap",
            getattr(opt, "conflict_refiner_gap_tau",
                    getattr(opt, "conflict_moe_gap_tau", 0.05)),
        ))
        self.close_tau = float(getattr(
            opt, "conflict_cost_close_gap",
            getattr(opt, "conflict_refiner_close_tau",
                    getattr(opt, "conflict_moe_close_tau", 0.03)),
        ))
        self.edge_cost_threshold = float(getattr(
            opt, "conflict_cost_edge_cost_threshold",
            getattr(opt, "conflict_refiner_edge_cost_threshold", 0.6),
        ))
        self.max_track_count = int(getattr(
            opt, "conflict_cost_max_component_tracks",
            getattr(opt, "conflict_refiner_max_subgraph_size", 5),
        ))
        self.max_det_count = int(getattr(
            opt, "conflict_cost_max_component_dets",
            getattr(opt, "conflict_refiner_max_det_size", 6),
        ))
        self.min_track_count = 2
        self.min_det_count = 2

    def build(self, cost_bundle, base_matches=None):
        cost = np.asarray(cost_bundle.C_base, dtype=float)
        if cost.size == 0 or cost.shape[0] == 0 or cost.shape[1] == 0:
            return []

        base_matches = self._normalise_matches(base_matches)
        row_features, top1_by_row, competing_by_row = self._row_features(cost)
        conflict_rows = set()
        for row, feature in row_features.items():
            if feature["top1_det"] < 0:
                continue
            if (
                feature["top1_top2_gap"] < self.gap_tau or
                feature["close_candidate_count"] >= 2 or
                competing_by_row.get(row, 0) >= 2
            ):
                conflict_rows.add(row)

        if not conflict_rows:
            return []

        row_to_dets = defaultdict(set)
        det_to_rows = defaultdict(set)
        candidate_dets = set()
        for row in sorted(conflict_rows):
            for det in self._candidate_dets(cost[row]):
                row_to_dets[row].add(det)
                det_to_rows[det].add(row)
                candidate_dets.add(det)

        # Add rows competing for conflict detections. This keeps the local
        # component closed under top-1 competition without taking over AMOT.
        for row, det in top1_by_row.items():
            if det in candidate_dets and np.isfinite(cost[row, det]) and cost[row, det] <= self.edge_cost_threshold:
                row_to_dets[row].add(det)
                det_to_rows[det].add(row)

        # Keep old stable assignments inside the component boundary.
        for row, det in base_matches:
            if row in row_to_dets or det in det_to_rows:
                row_to_dets[row].add(det)
                det_to_rows[det].add(row)

        components = self._connected_components(row_to_dets, det_to_rows)
        subgraphs = []
        for component_id, (rows, dets) in enumerate(components):
            if len(rows) < self.min_track_count or len(dets) < self.min_det_count:
                continue
            rows = sorted(rows)
            dets = sorted(dets)
            features = {row: dict(row_features.get(row, {})) for row in rows}
            gaps = [features[row].get("top1_top2_gap", 0.0) for row in rows]
            close_counts = [int(features[row].get("close_candidate_count", 0)) for row in rows]
            competing = [int(competing_by_row.get(row, 0)) for row in rows]
            conflict_score = self._conflict_score(gaps, close_counts, competing)
            skip_reason = ""
            if len(rows) > self.max_track_count or len(dets) > self.max_det_count:
                skip_reason = "subgraph_too_large"
            subgraphs.append(ConflictSubgraph(
                subgraph_id=component_id,
                track_rows=rows,
                det_cols=dets,
                base_cost_submatrix=cost[np.ix_(rows, dets)].copy(),
                conflict_score=conflict_score,
                top_gap_stats={
                    "min": float(np.min(gaps)) if gaps else 0.0,
                    "mean": float(np.mean(gaps)) if gaps else 0.0,
                    "max": float(np.max(gaps)) if gaps else 0.0,
                },
                competing_tracks=max(competing) if competing else 0,
                close_candidate_count=max(close_counts) if close_counts else 0,
                row_features=features,
                skip_reason=skip_reason,
            ))
        return subgraphs

    def _row_features(self, cost):
        top1_counts = defaultdict(int)
        top1_by_row = {}
        features = {}
        for row in range(cost.shape[0]):
            row_cost = np.asarray(cost[row], dtype=float)
            finite = np.isfinite(row_cost)
            if not np.any(finite):
                features[row] = {
                    "top1_det": -1,
                    "top1_cost": 0.0,
                    "top2_det": -1,
                    "top2_cost": 0.0,
                    "top1_top2_gap": 0.0,
                    "close_candidate_count": 0,
                }
                continue
            safe = np.where(finite, row_cost, np.inf)
            order = np.argsort(safe)
            top1 = int(order[0])
            top2 = int(order[1]) if len(order) > 1 and np.isfinite(safe[order[1]]) else -1
            top1_cost = float(safe[top1])
            top2_cost = float(safe[top2]) if top2 >= 0 else top1_cost
            gap = max(0.0, top2_cost - top1_cost)
            close_count = int(np.sum(safe <= min(self.edge_cost_threshold, top1_cost + self.close_tau)))
            features[row] = {
                "top1_det": top1,
                "top1_cost": top1_cost,
                "top2_det": top2,
                "top2_cost": top2_cost,
                "top1_top2_gap": gap,
                "close_candidate_count": close_count,
            }
            top1_by_row[row] = top1
            if top1_cost <= self.edge_cost_threshold:
                top1_counts[top1] += 1

        competing_by_row = {
            row: int(top1_counts.get(det, 0))
            for row, det in top1_by_row.items()
        }
        for row, count in competing_by_row.items():
            features[row]["competing_tracks"] = count
        return features, top1_by_row, competing_by_row

    def _candidate_dets(self, row_cost):
        finite = np.isfinite(row_cost)
        if not np.any(finite):
            return []
        safe = np.where(finite, row_cost, np.inf)
        top1 = float(np.min(safe))
        limit = min(self.edge_cost_threshold, top1 + self.close_tau)
        dets = [int(det) for det in np.where(safe <= limit)[0]]
        if not dets:
            det = int(np.argmin(safe))
            if np.isfinite(safe[det]) and safe[det] <= self.edge_cost_threshold:
                dets = [det]
        return dets

    @staticmethod
    def _connected_components(row_to_dets, det_to_rows):
        unseen_rows = set(row_to_dets.keys())
        components = []
        while unseen_rows:
            start = unseen_rows.pop()
            rows = set([start])
            dets = set()
            queue = deque([("r", start)])
            while queue:
                kind, idx = queue.popleft()
                if kind == "r":
                    for det in row_to_dets.get(idx, ()):
                        if det not in dets:
                            dets.add(det)
                            queue.append(("d", det))
                else:
                    for row in det_to_rows.get(idx, ()):
                        if row not in rows:
                            rows.add(row)
                            unseen_rows.discard(row)
                            queue.append(("r", row))
            components.append((rows, dets))
        return components

    def _conflict_score(self, gaps, close_counts, competing):
        if not gaps:
            return 0.0
        gap_score = max(0.0, min(1.0, (self.gap_tau - min(gaps)) / max(self.gap_tau, 1e-12)))
        close_score = min(1.0, max(0, max(close_counts) - 1) / 4.0) if close_counts else 0.0
        compete_score = min(1.0, max(0, max(competing) - 1) / 4.0) if competing else 0.0
        return float(max(gap_score, close_score, compete_score))

    @staticmethod
    def _normalise_matches(matches):
        if matches is None:
            return []
        arr = np.asarray(matches)
        if arr.size == 0:
            return []
        arr = arr.reshape(-1, 2)
        return [(int(row), int(det)) for row, det in arr]
