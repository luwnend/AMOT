#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path[:0] = [str(PROJECT_ROOT / "DCNv2"), str(SRC_ROOT), str(SRC_ROOT / "lib")]

import _init_paths  # noqa: F401,E402
import torch  # noqa: E402

from lib.opts import opts  # noqa: E402
import lib.datasets.dataset.jde as datasets  # noqa: E402
from lib.tracking_utils.log import logger  # noqa: E402
from track_AMOT import eval_seq  # noqa: E402


DEFAULT_SEQS = ["uav0000249_02688_v", "uav0000188_00000_v"]


def build_opt_args(args):
    opt_args = []
    if args.use_flow_moe:
        opt_args.append("--use_flow_moe")
    if args.use_flow_moe_rerank:
        opt_args.append("--use_flow_moe_rerank")
    if args.use_conflict_moe:
        opt_args.append("--use_conflict_moe")
    if args.use_conflict_cost_refiner:
        opt_args.append("--use_conflict_cost_refiner")
    if args.conflict_cost_refiner_debug:
        opt_args.append("--conflict_cost_refiner_debug")
    if args.conflict_cost_refiner_debug_file:
        opt_args.extend(["--conflict_cost_refiner_debug_file", args.conflict_cost_refiner_debug_file])
    if args.conflict_cost_tau_gap is not None:
        opt_args.extend(["--conflict_cost_tau_gap", str(args.conflict_cost_tau_gap)])
    if args.conflict_cost_close_gap is not None:
        opt_args.extend(["--conflict_cost_close_gap", str(args.conflict_cost_close_gap)])
    if args.conflict_cost_max_component_tracks is not None:
        opt_args.extend(["--conflict_cost_max_component_tracks", str(args.conflict_cost_max_component_tracks)])
    if args.conflict_cost_max_component_dets is not None:
        opt_args.extend(["--conflict_cost_max_component_dets", str(args.conflict_cost_max_component_dets)])
    if args.conflict_cost_base_alpha is not None:
        opt_args.extend(["--conflict_cost_base_alpha", str(args.conflict_cost_base_alpha)])
    if args.conflict_cost_max_delta is not None:
        opt_args.extend(["--conflict_cost_max_delta", str(args.conflict_cost_max_delta)])
    if args.conflict_cost_min_expert_conf is not None:
        opt_args.extend(["--conflict_cost_min_expert_conf", str(args.conflict_cost_min_expert_conf)])
    if args.conflict_cost_max_modified_rows_per_frame is not None:
        opt_args.extend(["--conflict_cost_max_modified_rows_per_frame", str(args.conflict_cost_max_modified_rows_per_frame)])
    if args.conflict_cost_expert_mode:
        opt_args.extend(["--conflict_cost_expert_mode", args.conflict_cost_expert_mode])
    if args.use_stage_aware_conflict_moe:
        opt_args.append("--use_stage_aware_conflict_moe")
    if args.stage_aware_conflict_debug:
        opt_args.append("--stage_aware_conflict_debug")
    if args.stage_aware_conflict_debug_file:
        opt_args.extend(["--stage_aware_conflict_debug_file", args.stage_aware_conflict_debug_file])
    if args.stage_aware_stages:
        opt_args.extend(["--stage_aware_stages", args.stage_aware_stages])
    if not args.stage_aware_enable_first:
        opt_args.append("--no_stage_aware_enable_first")
    if args.stage_aware_enable_second:
        opt_args.append("--stage_aware_enable_second")
    if args.stage_aware_enable_unconfirmed:
        opt_args.append("--stage_aware_enable_unconfirmed")
    if args.stage_aware_first_alpha is not None:
        opt_args.extend(["--stage_aware_first_alpha", str(args.stage_aware_first_alpha)])
    if args.stage_aware_first_max_delta is not None:
        opt_args.extend(["--stage_aware_first_max_delta", str(args.stage_aware_first_max_delta)])
    if args.stage_aware_first_min_conflict is not None:
        opt_args.extend(["--stage_aware_first_min_conflict", str(args.stage_aware_first_min_conflict)])
    if args.stage_aware_second_alpha is not None:
        opt_args.extend(["--stage_aware_second_alpha", str(args.stage_aware_second_alpha)])
    if args.stage_aware_second_max_delta is not None:
        opt_args.extend(["--stage_aware_second_max_delta", str(args.stage_aware_second_max_delta)])
    if args.stage_aware_second_min_conflict is not None:
        opt_args.extend(["--stage_aware_second_min_conflict", str(args.stage_aware_second_min_conflict)])
    if args.stage_aware_unconfirmed_alpha is not None:
        opt_args.extend(["--stage_aware_unconfirmed_alpha", str(args.stage_aware_unconfirmed_alpha)])
    if args.stage_aware_unconfirmed_max_delta is not None:
        opt_args.extend(["--stage_aware_unconfirmed_max_delta", str(args.stage_aware_unconfirmed_max_delta)])
    if args.stage_aware_unconfirmed_min_conflict is not None:
        opt_args.extend(["--stage_aware_unconfirmed_min_conflict", str(args.stage_aware_unconfirmed_min_conflict)])
    if args.stage_aware_min_det_score is not None:
        opt_args.extend(["--stage_aware_min_det_score", str(args.stage_aware_min_det_score)])
    if args.stage_aware_max_modified_rows_per_frame is not None:
        opt_args.extend(["--stage_aware_max_modified_rows_per_frame", str(args.stage_aware_max_modified_rows_per_frame)])
    if args.stage_aware_safe_bias:
        opt_args.extend(["--stage_aware_safe_bias", args.stage_aware_safe_bias])
    if args.stage_aware_expert_mode:
        opt_args.extend(["--stage_aware_expert_mode", args.stage_aware_expert_mode])
    if args.stage_aware_use_flow_cue:
        opt_args.append("--stage_aware_use_flow_cue")
    if args.stage_aware_flow_cue_debug:
        opt_args.append("--stage_aware_flow_cue_debug")
    if args.use_motion_source_moe:
        opt_args.append("--use_motion_source_moe")
    if args.motion_moe_debug:
        opt_args.append("--motion_moe_debug")
    if args.motion_moe_debug_file:
        opt_args.extend(["--motion_moe_debug_file", args.motion_moe_debug_file])
    if args.motion_moe_mode:
        opt_args.extend(["--motion_moe_mode", args.motion_moe_mode])
    if args.motion_moe_routing:
        opt_args.extend(["--motion_moe_routing", args.motion_moe_routing])
    if args.motion_moe_base_alpha is not None:
        opt_args.extend(["--motion_moe_base_alpha", str(args.motion_moe_base_alpha)])
    if args.motion_moe_alpha_max is not None:
        opt_args.extend(["--motion_moe_alpha_max", str(args.motion_moe_alpha_max)])
    if args.motion_moe_global_min_conf is not None:
        opt_args.extend(["--motion_moe_global_min_conf", str(args.motion_moe_global_min_conf)])
    if args.motion_moe_global_min_inlier_ratio is not None:
        opt_args.extend(["--motion_moe_global_min_inlier_ratio", str(args.motion_moe_global_min_inlier_ratio)])
    if args.motion_moe_global_min_coverage is not None:
        opt_args.extend(["--motion_moe_global_min_coverage", str(args.motion_moe_global_min_coverage)])
    if args.motion_moe_global_max_reproj_error is not None:
        opt_args.extend(["--motion_moe_global_max_reproj_error", str(args.motion_moe_global_max_reproj_error)])
    if args.motion_moe_local_min_conf is not None:
        opt_args.extend(["--motion_moe_local_min_conf", str(args.motion_moe_local_min_conf)])
    if args.motion_moe_local_min_points is not None:
        opt_args.extend(["--motion_moe_local_min_points", str(args.motion_moe_local_min_points)])
    if args.motion_moe_local_min_direction_consistency is not None:
        opt_args.extend(["--motion_moe_local_min_direction_consistency", str(args.motion_moe_local_min_direction_consistency)])
    if args.motion_moe_local_min_residual_mag is not None:
        opt_args.extend(["--motion_moe_local_min_residual_mag", str(args.motion_moe_local_min_residual_mag)])
    if args.motion_moe_stable_gap is not None:
        opt_args.extend(["--motion_moe_stable_gap", str(args.motion_moe_stable_gap)])
    if args.motion_moe_stable_cost is not None:
        opt_args.extend(["--motion_moe_stable_cost", str(args.motion_moe_stable_cost)])
    if not args.motion_moe_exclude_foreground:
        opt_args.append("--no_motion_moe_exclude_foreground")
    if args.motion_moe_foreground_dilation is not None:
        opt_args.extend(["--motion_moe_foreground_dilation", str(args.motion_moe_foreground_dilation)])
    if args.motion_moe_min_track_area is not None:
        opt_args.extend(["--motion_moe_min_track_area", str(args.motion_moe_min_track_area)])
    if not args.motion_moe_small_object_safe:
        opt_args.append("--no_motion_moe_small_object_safe")
    if args.motion_moe_probe_flow:
        opt_args.append("--motion_moe_probe_flow")
    if args.motion_moe_enable_agreement_gate:
        opt_args.append("--motion_moe_enable_agreement_gate")
    if args.motion_moe_v11_debug:
        opt_args.append("--motion_moe_v11_debug")
    if args.motion_moe_uni_gap_thresh is not None:
        opt_args.extend(["--motion_moe_uni_gap_thresh", str(args.motion_moe_uni_gap_thresh)])
    if args.motion_moe_iou_gap_thresh is not None:
        opt_args.extend(["--motion_moe_iou_gap_thresh", str(args.motion_moe_iou_gap_thresh)])
    if args.motion_moe_topk_agreement is not None:
        opt_args.extend(["--motion_moe_topk_agreement", str(args.motion_moe_topk_agreement)])
    if args.motion_moe_min_det_score is not None:
        opt_args.extend(["--motion_moe_min_det_score", str(args.motion_moe_min_det_score)])
    if args.motion_moe_delta_max is not None:
        opt_args.extend(["--motion_moe_delta_max", str(args.motion_moe_delta_max)])
    if args.motion_moe_camera_alpha_max is not None:
        opt_args.extend(["--motion_moe_camera_alpha_max", str(args.motion_moe_camera_alpha_max)])
    if args.motion_moe_local_alpha_max is not None:
        opt_args.extend(["--motion_moe_local_alpha_max", str(args.motion_moe_local_alpha_max)])
    if args.motion_moe_require_app_agreement:
        opt_args.append("--motion_moe_require_app_agreement")
    if args.motion_moe_require_uni_agreement:
        opt_args.append("--motion_moe_require_uni_agreement")
    if args.use_conflict_refiner:
        opt_args.append("--use_conflict_refiner")
    if args.conflict_refiner_debug:
        opt_args.append("--conflict_refiner_debug")
    if args.conflict_refiner_debug_file:
        opt_args.extend(["--conflict_refiner_debug_file", args.conflict_refiner_debug_file])
    if args.conflict_refiner_stage:
        opt_args.extend(["--conflict_refiner_stage", args.conflict_refiner_stage])
    if args.conflict_refiner_safe_mode:
        opt_args.extend(["--conflict_refiner_safe_mode", args.conflict_refiner_safe_mode])
    if args.conflict_refiner_max_subgraph_size is not None:
        opt_args.extend(["--conflict_refiner_max_subgraph_size", str(args.conflict_refiner_max_subgraph_size)])
    if args.conflict_refiner_max_det_size is not None:
        opt_args.extend(["--conflict_refiner_max_det_size", str(args.conflict_refiner_max_det_size)])
    if args.conflict_refiner_min_cost_gain is not None:
        opt_args.extend(["--conflict_refiner_min_cost_gain", str(args.conflict_refiner_min_cost_gain)])
    if not args.conflict_refiner_protect_high_confidence:
        opt_args.append("--no_conflict_refiner_protect_high_confidence")
    if args.conflict_refiner_max_changes_per_frame is not None:
        opt_args.extend(["--conflict_refiner_max_changes_per_frame", str(args.conflict_refiner_max_changes_per_frame)])
    if args.conflict_refiner_edge_cost_threshold is not None:
        opt_args.extend(["--conflict_refiner_edge_cost_threshold", str(args.conflict_refiner_edge_cost_threshold)])
    if args.conflict_refiner_gap_tau is not None:
        opt_args.extend(["--conflict_refiner_gap_tau", str(args.conflict_refiner_gap_tau)])
    if args.conflict_refiner_close_tau is not None:
        opt_args.extend(["--conflict_refiner_close_tau", str(args.conflict_refiner_close_tau)])
    if args.conflict_refiner_high_conf_score is not None:
        opt_args.extend(["--conflict_refiner_high_conf_score", str(args.conflict_refiner_high_conf_score)])
    if args.conflict_refiner_high_conf_cost is not None:
        opt_args.extend(["--conflict_refiner_high_conf_cost", str(args.conflict_refiner_high_conf_cost)])
    if args.conflict_refiner_ablation:
        opt_args.extend(["--conflict_refiner_ablation", args.conflict_refiner_ablation])
    if args.conflict_refiner_disable_safety:
        opt_args.append("--conflict_refiner_disable_safety")
    if args.use_conflict_value_gate:
        opt_args.append("--use_conflict_value_gate")
    if args.value_gate_debug:
        opt_args.append("--value_gate_debug")
    if args.use_conflict_value_gate_v21:
        opt_args.append("--use_conflict_value_gate_v21")
    if args.value21_debug:
        opt_args.append("--value21_debug")
    if args.conflict_moe_debug_file:
        opt_args.extend(["--conflict_moe_debug_file", args.conflict_moe_debug_file])
    if args.conflict_gap_tau is not None:
        opt_args.extend(["--conflict_moe_gap_tau", str(args.conflict_gap_tau)])
    if args.conflict_close_tau is not None:
        opt_args.extend(["--conflict_moe_close_tau", str(args.conflict_close_tau)])
    if args.conflict_min_conf is not None:
        opt_args.extend(["--conflict_moe_min_conf", str(args.conflict_min_conf)])
    if args.conflict_min_expert_gap is not None:
        opt_args.extend(["--conflict_moe_min_expert_gap", str(args.conflict_min_expert_gap)])
    if args.conflict_max_alpha is not None:
        opt_args.extend(["--conflict_moe_max_alpha", str(args.conflict_max_alpha)])
    if args.conflict_min_delta is not None:
        opt_args.extend(["--conflict_moe_min_delta", str(args.conflict_min_delta)])
    if args.conflict_max_delta is not None:
        opt_args.extend(["--conflict_moe_max_delta", str(args.conflict_max_delta)])
    if args.conflict_top1_bonus is not None:
        opt_args.extend(["--conflict_moe_top1_bonus", str(args.conflict_top1_bonus)])
    if args.use_conflict_delta_shaping:
        opt_args.append("--use_conflict_delta_shaping")
    if args.conflict_delta_shape_strength is not None:
        opt_args.extend(["--conflict_delta_shape_strength", str(args.conflict_delta_shape_strength)])
    if args.conflict_delta_shape_old_top1_push is not None:
        opt_args.extend(["--conflict_delta_shape_old_top1_push", str(args.conflict_delta_shape_old_top1_push)])
    if args.conflict_delta_shape_low_leverage_scale is not None:
        opt_args.extend(["--conflict_delta_shape_low_leverage_scale", str(args.conflict_delta_shape_low_leverage_scale)])
    if args.conflict_delta_shape_max_delta is not None:
        opt_args.extend(["--conflict_delta_shape_max_delta", str(args.conflict_delta_shape_max_delta)])
    if args.value_tau_vulnerable_gap is not None:
        opt_args.extend(["--value_tau_vulnerable_gap", str(args.value_tau_vulnerable_gap)])
    if args.value_tau_expert_conf is not None:
        opt_args.extend(["--value_tau_expert_conf", str(args.value_tau_expert_conf)])
    if args.value_tau_expert_gap is not None:
        opt_args.extend(["--value_tau_expert_gap", str(args.value_tau_expert_gap)])
    if args.value_tau_delta_norm is not None:
        opt_args.extend(["--value_tau_delta_norm", str(args.value_tau_delta_norm)])
    if args.value_tau_residual_mag is not None:
        opt_args.extend(["--value_tau_residual_mag", str(args.value_tau_residual_mag)])
    if args.value_tau_direction_consistency is not None:
        opt_args.extend(["--value_tau_direction_consistency", str(args.value_tau_direction_consistency)])
    if not args.value_enable_no_effect_filter:
        opt_args.append("--no_value_enable_no_effect_filter")
    if not args.value_enable_harm_avoidance:
        opt_args.append("--no_value_enable_harm_avoidance")
    if args.value21_hard_min_conf is not None:
        opt_args.extend(["--value21_hard_min_conf", str(args.value21_hard_min_conf)])
    if args.value21_hard_min_delta is not None:
        opt_args.extend(["--value21_hard_min_delta", str(args.value21_hard_min_delta)])
    if args.value21_score_threshold is not None:
        opt_args.extend(["--value21_score_threshold", str(args.value21_score_threshold)])
    if args.value21_alpha_min_scale is not None:
        opt_args.extend(["--value21_alpha_min_scale", str(args.value21_alpha_min_scale)])
    if args.value21_alpha_max_scale is not None:
        opt_args.extend(["--value21_alpha_max_scale", str(args.value21_alpha_max_scale)])
    if not args.value21_enable_soft_no_effect_penalty:
        opt_args.append("--no_value21_enable_soft_no_effect_penalty")
    if not args.value21_enable_soft_harm_penalty:
        opt_args.append("--no_value21_enable_soft_harm_penalty")
    if args.flow_moe_debug:
        opt_args.append("--flow_moe_debug")
    if args.flow_moe_debug_file:
        opt_args.extend(["--flow_moe_debug_file", args.flow_moe_debug_file])
    if args.association_debug_file:
        opt_args.extend(["--association_debug_file", args.association_debug_file])
    opt_args.extend(["--flow_router_mode", "score_top1"])
    opt_args.extend(["--flow_moe_route_threshold", str(args.route_threshold)])
    opt_args.extend(["--flow_moe_min_top_gap", str(args.min_top_gap)])
    opt_args.extend(["--flow_moe_residual_gain_threshold", str(args.residual_gain_threshold)])
    opt_args.extend(["--flow_moe_aff_w_inlier", str(args.aff_w_inlier)])
    opt_args.extend(["--flow_moe_aff_w_coverage", str(args.aff_w_coverage)])
    opt_args.extend(["--flow_moe_aff_w_residual", str(args.aff_w_residual)])
    opt_args.extend(["--flow_moe_homo_w_inlier", str(args.homo_w_inlier)])
    opt_args.extend(["--flow_moe_homo_w_coverage", str(args.homo_w_coverage)])
    opt_args.extend(["--flow_moe_homo_w_residual", str(args.homo_w_residual)])
    opt_args.extend(["--flow_moe_res_w_mag", str(args.res_w_mag)])
    opt_args.extend(["--flow_moe_res_w_dir", str(args.res_w_dir)])
    opt_args.extend(["--flow_moe_res_w_dynamic", str(args.res_w_dynamic)])
    if args.use_gmc:
        opt_args.append("--use_gmc")
        opt_args.extend(["--gmc_method", args.gmc_method])
    if args.use_geo_prior:
        opt_args.append("--use_geo_prior")
        opt_args.extend(["--geo_cache_dir", args.geo_cache_dir])
        opt_args.append("--geo_allow_approx_intrinsics")
    return opt_args


def run_seq(seq, args):
    opt = opts().init(build_opt_args(args))
    opt.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seq_dir = PROJECT_ROOT / "data/VisDrone2019/test_dev/sequences" / seq
    files = sorted(seq_dir.glob("*.jpg"))[:args.max_frames]
    if len(files) == 0:
        raise RuntimeError("no frames found in {}".format(seq_dir))
    data_loader = datasets.LoadImages([str(path) for path in files], opt.img_size)
    result_root = PROJECT_ROOT / "data/VisDrone2019/test_dev/results" / args.exp_name
    result_root.mkdir(parents=True, exist_ok=True)
    result_file = result_root / "{}.txt".format(seq)
    frame_count, avg_time, calls = eval_seq(
        opt,
        data_loader,
        "mot",
        str(result_file),
        seq_name=seq,
        save_dir=None,
        show_image=False,
        frame_rate=30,
    )
    return {
        "seq": seq,
        "frames": frame_count,
        "fps": 1.0 / max(avg_time, 1e-12) if calls > 0 else 0.0,
        "device": opt.device,
        "result": str(result_file),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Flow-MoE-AMOT on a small sequence subset")
    parser.add_argument("--seq", action="append", default=None, help="sequence to run; repeatable")
    parser.add_argument("--allow-custom-seqs", action="store_true", help="required when --seq changes default set")
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--exp-name", default="flow_moe_tracking_2seq")
    parser.add_argument("--use-flow-moe", action="store_true", default=True)
    parser.add_argument("--no-flow-moe", action="store_false", dest="use_flow_moe")
    parser.add_argument("--use-flow-moe-rerank", action="store_true")
    parser.add_argument("--use-conflict-moe", action="store_true")
    parser.add_argument("--use-conflict-cost-refiner", action="store_true")
    parser.add_argument("--conflict-cost-refiner-debug", action="store_true")
    parser.add_argument("--conflict-cost-refiner-debug-file", default="")
    parser.add_argument("--conflict-cost-tau-gap", type=float, default=0.05)
    parser.add_argument("--conflict-cost-close-gap", type=float, default=0.03)
    parser.add_argument("--conflict-cost-max-component-tracks", type=int, default=5)
    parser.add_argument("--conflict-cost-max-component-dets", type=int, default=6)
    parser.add_argument("--conflict-cost-base-alpha", type=float, default=0.85)
    parser.add_argument("--conflict-cost-max-delta", type=float, default=0.25)
    parser.add_argument("--conflict-cost-min-expert-conf", type=float, default=0.20)
    parser.add_argument("--conflict-cost-max-modified-rows-per-frame", type=int, default=128)
    parser.add_argument("--conflict-cost-expert-mode", default="full",
                        choices=["full", "global_only", "residual_only", "safe_only"])
    parser.add_argument("--use-stage-aware-conflict-moe", action="store_true")
    parser.add_argument("--stage-aware-conflict-debug", action="store_true")
    parser.add_argument("--stage-aware-conflict-debug-file", default="")
    parser.add_argument("--stage-aware-stages", default="first,second,unconfirmed")
    parser.add_argument("--stage-aware-enable-first", action="store_true", default=True)
    parser.add_argument("--no-stage-aware-enable-first", action="store_false", dest="stage_aware_enable_first")
    parser.add_argument("--stage-aware-enable-second", action="store_true")
    parser.add_argument("--stage-aware-enable-unconfirmed", action="store_true")
    parser.add_argument("--stage-aware-first-alpha", type=float, default=0.30)
    parser.add_argument("--stage-aware-first-max-delta", type=float, default=0.15)
    parser.add_argument("--stage-aware-first-min-conflict", type=float, default=0.20)
    parser.add_argument("--stage-aware-second-alpha", type=float, default=0.10)
    parser.add_argument("--stage-aware-second-max-delta", type=float, default=0.05)
    parser.add_argument("--stage-aware-second-min-conflict", type=float, default=0.40)
    parser.add_argument("--stage-aware-unconfirmed-alpha", type=float, default=0.05)
    parser.add_argument("--stage-aware-unconfirmed-max-delta", type=float, default=0.03)
    parser.add_argument("--stage-aware-unconfirmed-min-conflict", type=float, default=0.60)
    parser.add_argument("--stage-aware-min-det-score", type=float, default=0.25)
    parser.add_argument("--stage-aware-max-modified-rows-per-frame", type=int, default=64)
    parser.add_argument("--stage-aware-safe-bias", default="normal")
    parser.add_argument("--stage-aware-expert-mode", default="full",
                        choices=["full", "global_only", "residual_only", "safe_only"])
    parser.add_argument("--stage-aware-use-flow-cue", action="store_true")
    parser.add_argument("--stage-aware-flow-cue-debug", action="store_true")
    parser.add_argument("--use-motion-source-moe", action="store_true")
    parser.add_argument("--motion-moe-debug", action="store_true")
    parser.add_argument("--motion-moe-debug-file", default="")
    parser.add_argument("--motion-moe-mode", default="full",
                        choices=["full", "kf_only", "camera_only", "local_only", "safe_only"])
    parser.add_argument("--motion-moe-routing", default="top1")
    parser.add_argument("--motion-moe-base-alpha", type=float, default=0.5)
    parser.add_argument("--motion-moe-alpha-max", type=float, default=0.7)
    parser.add_argument("--motion-moe-global-min-conf", type=float, default=0.45)
    parser.add_argument("--motion-moe-global-min-inlier-ratio", type=float, default=0.35)
    parser.add_argument("--motion-moe-global-min-coverage", type=float, default=0.20)
    parser.add_argument("--motion-moe-global-max-reproj-error", type=float, default=4.0)
    parser.add_argument("--motion-moe-local-min-conf", type=float, default=0.45)
    parser.add_argument("--motion-moe-local-min-points", type=int, default=6)
    parser.add_argument("--motion-moe-local-min-direction-consistency", type=float, default=0.45)
    parser.add_argument("--motion-moe-local-min-residual-mag", type=float, default=1.0)
    parser.add_argument("--motion-moe-stable-gap", type=float, default=0.15)
    parser.add_argument("--motion-moe-stable-cost", type=float, default=0.25)
    parser.add_argument("--motion-moe-exclude-foreground", action="store_true", default=True)
    parser.add_argument("--no-motion-moe-exclude-foreground", action="store_false", dest="motion_moe_exclude_foreground")
    parser.add_argument("--motion-moe-foreground-dilation", type=int, default=8)
    parser.add_argument("--motion-moe-min-track-area", type=float, default=64.0)
    parser.add_argument("--motion-moe-small-object-safe", action="store_true", default=True)
    parser.add_argument("--no-motion-moe-small-object-safe", action="store_false", dest="motion_moe_small_object_safe")
    parser.add_argument("--motion-moe-probe-flow", action="store_true")
    parser.add_argument("--motion-moe-enable-agreement-gate", action="store_true")
    parser.add_argument("--motion-moe-v11-debug", action="store_true")
    parser.add_argument("--motion-moe-uni-gap-thresh", type=float, default=0.05)
    parser.add_argument("--motion-moe-iou-gap-thresh", type=float, default=0.05)
    parser.add_argument("--motion-moe-topk-agreement", type=int, default=3)
    parser.add_argument("--motion-moe-min-det-score", type=float, default=0.25)
    parser.add_argument("--motion-moe-delta-max", type=float, default=1.0)
    parser.add_argument("--motion-moe-camera-alpha-max", type=float, default=None)
    parser.add_argument("--motion-moe-local-alpha-max", type=float, default=None)
    parser.add_argument("--motion-moe-require-app-agreement", action="store_true")
    parser.add_argument("--motion-moe-require-uni-agreement", action="store_true")
    parser.add_argument("--use-conflict-refiner", action="store_true")
    parser.add_argument("--conflict-refiner-debug", action="store_true")
    parser.add_argument("--conflict-refiner-debug-file", default="")
    parser.add_argument("--conflict-refiner-stage", default="first")
    parser.add_argument("--conflict-refiner-safe-mode", default="strict")
    parser.add_argument("--conflict-refiner-max-subgraph-size", type=int, default=5)
    parser.add_argument("--conflict-refiner-max-det-size", type=int, default=6)
    parser.add_argument("--conflict-refiner-min-cost-gain", type=float, default=0.001)
    parser.add_argument("--conflict-refiner-protect-high-confidence", action="store_true", default=True)
    parser.add_argument("--no-conflict-refiner-protect-high-confidence", action="store_false", dest="conflict_refiner_protect_high_confidence")
    parser.add_argument("--conflict-refiner-max-changes-per-frame", type=int, default=4)
    parser.add_argument("--conflict-refiner-edge-cost-threshold", type=float, default=0.6)
    parser.add_argument("--conflict-refiner-gap-tau", type=float, default=0.05)
    parser.add_argument("--conflict-refiner-close-tau", type=float, default=0.03)
    parser.add_argument("--conflict-refiner-high-conf-score", type=float, default=0.65)
    parser.add_argument("--conflict-refiner-high-conf-cost", type=float, default=0.25)
    parser.add_argument("--conflict-refiner-ablation", default="full")
    parser.add_argument("--conflict-refiner-disable-safety", action="store_true")
    parser.add_argument("--use-conflict-value-gate", action="store_true")
    parser.add_argument("--value-gate-debug", action="store_true")
    parser.add_argument("--use-conflict-value-gate-v21", action="store_true")
    parser.add_argument("--value21-debug", action="store_true")
    parser.add_argument("--conflict-moe-debug-file", default="")
    parser.add_argument("--conflict-gap-tau", type=float, default=None)
    parser.add_argument("--conflict-close-tau", type=float, default=None)
    parser.add_argument("--conflict-min-conf", type=float, default=None)
    parser.add_argument("--conflict-min-expert-gap", type=float, default=None)
    parser.add_argument("--conflict-max-alpha", type=float, default=None)
    parser.add_argument("--conflict-min-delta", type=float, default=None)
    parser.add_argument("--conflict-max-delta", type=float, default=None)
    parser.add_argument("--conflict-top1-bonus", type=float, default=None)
    parser.add_argument("--use-conflict-delta-shaping", action="store_true")
    parser.add_argument("--conflict-delta-shape-strength", type=float, default=None)
    parser.add_argument("--conflict-delta-shape-old-top1-push", type=float, default=None)
    parser.add_argument("--conflict-delta-shape-low-leverage-scale", type=float, default=None)
    parser.add_argument("--conflict-delta-shape-max-delta", type=float, default=None)
    parser.add_argument("--value-tau-vulnerable-gap", type=float, default=None)
    parser.add_argument("--value-tau-expert-conf", type=float, default=None)
    parser.add_argument("--value-tau-expert-gap", type=float, default=None)
    parser.add_argument("--value-tau-delta-norm", type=float, default=None)
    parser.add_argument("--value-tau-residual-mag", type=float, default=None)
    parser.add_argument("--value-tau-direction-consistency", type=float, default=None)
    parser.add_argument("--value-enable-no-effect-filter", action="store_true", default=True)
    parser.add_argument("--no-value-enable-no-effect-filter", action="store_false", dest="value_enable_no_effect_filter")
    parser.add_argument("--value-enable-harm-avoidance", action="store_true", default=True)
    parser.add_argument("--no-value-enable-harm-avoidance", action="store_false", dest="value_enable_harm_avoidance")
    parser.add_argument("--value21-hard-min-conf", type=float, default=None)
    parser.add_argument("--value21-hard-min-delta", type=float, default=None)
    parser.add_argument("--value21-score-threshold", type=float, default=None)
    parser.add_argument("--value21-alpha-min-scale", type=float, default=None)
    parser.add_argument("--value21-alpha-max-scale", type=float, default=None)
    parser.add_argument("--value21-enable-soft-no-effect-penalty", action="store_true", default=True)
    parser.add_argument("--no-value21-enable-soft-no-effect-penalty", action="store_false", dest="value21_enable_soft_no_effect_penalty")
    parser.add_argument("--value21-enable-soft-harm-penalty", action="store_true", default=True)
    parser.add_argument("--no-value21-enable-soft-harm-penalty", action="store_false", dest="value21_enable_soft_harm_penalty")
    parser.add_argument("--flow-moe-debug", action="store_true")
    parser.add_argument("--flow-moe-debug-file", default="")
    parser.add_argument("--association-debug-file", default="")
    parser.add_argument("--use-gmc", action="store_true")
    parser.add_argument("--gmc-method", default="sparseOptFlow")
    parser.add_argument("--use-geo-prior", action="store_true")
    parser.add_argument("--geo-cache-dir", default=str(PROJECT_ROOT / "reports/geo_crossseq_50f/cache/old_rebuilt_default"))
    parser.add_argument("--route-threshold", type=float, default=0.35)
    parser.add_argument("--min-top-gap", type=float, default=0.05)
    parser.add_argument("--residual-gain-threshold", type=float, default=0.12)
    parser.add_argument("--aff-w-inlier", type=float, default=0.55)
    parser.add_argument("--aff-w-coverage", type=float, default=0.35)
    parser.add_argument("--aff-w-residual", type=float, default=0.25)
    parser.add_argument("--homo-w-inlier", type=float, default=0.50)
    parser.add_argument("--homo-w-coverage", type=float, default=0.40)
    parser.add_argument("--homo-w-residual", type=float, default=0.30)
    parser.add_argument("--res-w-mag", type=float, default=0.35)
    parser.add_argument("--res-w-dir", type=float, default=0.45)
    parser.add_argument("--res-w-dynamic", type=float, default=0.30)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logger.setLevel(getattr(logging, args.log_level))
    seqs = args.seq or DEFAULT_SEQS
    if seqs != DEFAULT_SEQS and not args.allow_custom_seqs:
        raise RuntimeError("custom sequences require --allow-custom-seqs")
    if args.max_frames > 50 and not args.allow_custom_seqs:
        raise RuntimeError("more than 50 frames requires --allow-custom-seqs")

    for seq in seqs:
        result = run_seq(seq, args)
        print("seq={seq} frames={frames} device={device} fps={fps:.2f} result={result}".format(**result))


if __name__ == "__main__":
    main()
