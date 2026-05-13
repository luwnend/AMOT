import csv
import os


class ConflictDebugWriter(object):
    """CSV writer for Conflict-MoE local reassignment decisions."""

    FIELDNAMES = [
        "seq", "frame", "stage", "cls_id", "subgraph_id",
        "selected_expert", "old_matches", "new_matches",
        "accepted", "reject_reason", "delta_norm", "cost_gain",
        "changed_assignment_count", "track_rows", "det_cols",
        "conflict_score", "top_gap_min", "top_gap_mean", "top_gap_max",
        "competing_tracks", "close_candidate_count", "expert_conf",
        "safe_mode",
    ]

    def __init__(self, path):
        self.path = path

    def write(self, record):
        if not self.path:
            return
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        file_exists = os.path.isfile(self.path) and os.path.getsize(self.path) > 0
        with open(self.path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)


class ConflictCostDebugWriter(object):
    """CSV writer for pre-assignment Conflict-MoE cost refinement."""

    FIELDNAMES = [
        "seq", "frame", "stage", "cls_id", "component_id",
        "track_rows", "det_cols", "row_count", "det_count",
        "conflict_score", "top_gap_min", "top_gap_mean", "top_gap_max",
        "competing_tracks", "close_candidate_count",
        "selected_expert", "expert_conf", "route_reason",
        "modified", "modified_rows", "skip_reason",
        "delta_norm", "delta_min", "delta_max",
        "expert_mode",
    ]

    def __init__(self, path):
        self.path = path

    def write_many(self, rows):
        if not self.path or not rows:
            return
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        file_exists = os.path.isfile(self.path) and os.path.getsize(self.path) > 0
        with open(self.path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDNAMES)
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)


def format_matches(matches, tracks=None, detections=None):
    if not matches:
        return ""
    parts = []
    for row, det in matches:
        row = int(row)
        det = int(det)
        track_id = row
        det_id = det
        if tracks is not None and 0 <= row < len(tracks):
            track_id = int(getattr(tracks[row], "track_id", row))
        if detections is not None and 0 <= det < len(detections):
            det_id = int(getattr(detections[det], "det_index", det))
        parts.append("{}:{}".format(track_id, det_id))
    return "|".join(parts)
