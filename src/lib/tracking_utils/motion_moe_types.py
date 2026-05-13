from dataclasses import dataclass, field

import numpy as np


@dataclass
class GlobalMotionCue:
    affine_matrix: object = None
    valid: bool = False
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    reprojection_error: float = 0.0
    spatial_coverage: float = 0.0
    global_motion_magnitude: float = 0.0
    global_confidence: float = 0.0
    reason: str = ""


@dataclass
class LocalResidualCue:
    track_id: int = -1
    residual_dx: float = 0.0
    residual_dy: float = 0.0
    residual_magnitude: float = 0.0
    direction_consistency: float = 0.0
    valid_point_count: int = 0
    valid_ratio: float = 0.0
    local_confidence: float = 0.0
    valid: bool = False
    reason: str = ""


@dataclass
class ExpertCost:
    expert_name: str
    cost: object
    valid: bool = True
    confidence: float = 0.0
    reason: str = ""


@dataclass
class RoutingDecision:
    selected_expert: str = "safe_keep_old"
    alpha: float = 0.0
    expert_confidence: float = 0.0
    conflict_score: float = 0.0
    reason: str = ""
    top1_cost: float = 0.0
    top1_top2_gap: float = 0.0
    close_candidate_count: int = 0
    category_rule: str = ""


@dataclass
class MotionMoEDebugRecord:
    data: dict = field(default_factory=dict)

    def to_dict(self):
        return dict(self.data)


def identity_affine():
    return np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
