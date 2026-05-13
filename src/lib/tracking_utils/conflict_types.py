from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


Match = Tuple[int, int]


@dataclass
class TrackInfo:
    track_id: int = -1
    tlwh: Optional[np.ndarray] = None
    tlbr: Optional[np.ndarray] = None
    cls_id: int = -1
    score: float = 0.0
    state: int = -1
    age: int = 0
    obj: Any = None


@dataclass
class DetectionInfo:
    det_id: int = -1
    tlwh: Optional[np.ndarray] = None
    tlbr: Optional[np.ndarray] = None
    score: float = 0.0
    cls_id: int = -1
    obj: Any = None


@dataclass
class CostBundle:
    C_base: np.ndarray
    track_indices: Sequence[int] = field(default_factory=list)
    det_indices: Sequence[int] = field(default_factory=list)
    stage: str = "first"
    cls_id: int = -1


@dataclass
class ConflictSubgraph:
    subgraph_id: int
    track_rows: List[int]
    det_cols: List[int]
    base_cost_submatrix: np.ndarray
    conflict_score: float
    top_gap_stats: Dict[str, float]
    competing_tracks: int
    close_candidate_count: int
    row_features: Dict[int, Dict[str, float]] = field(default_factory=dict)
    skip_reason: str = ""


@dataclass
class ExpertDelta:
    expert_name: str
    delta_cost: np.ndarray
    delta_norm: float
    expert_conf: float
    reason: str = ""


@dataclass
class LocalAssignmentResult:
    subgraph_id: int
    old_matches: List[Match]
    new_matches: List[Match]
    accepted: bool
    reject_reason: str
    cost_gain: float
    changed_assignment_count: int
    selected_expert: str = "safe_keep_old"
    expert_conf: float = 0.0
    delta_norm: float = 0.0


@dataclass
class DebugRecord:
    seq: str
    frame: int
    stage: str
    cls_id: int
    subgraph_id: int
    selected_expert: str
    old_matches: str
    new_matches: str
    accepted: int
    reject_reason: str
    delta_norm: float
    cost_gain: float
    changed_assignment_count: int
