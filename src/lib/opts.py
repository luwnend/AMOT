from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import os


class opts(object):
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # basic experiment setting
        self.parser.add_argument('--task', default='mot', help='mot')
        self.parser.add_argument('--dataset', default='jde', help='jde')
        self.parser.add_argument('--exp_id', default='default')
        self.parser.add_argument('--test', action='store_true')
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

        self.parser.add_argument('--load_model',
                                 default=os.path.join(project_root, 'models', 'visdrone.pth'),
                                 help='path to pretrained model')
        self.parser.add_argument('--resume',
                                 action='store_true',
                                 help='resume an experiment. '
                                      'Reloaded the optimizer parameter and '
                                      'set load_model to model_last.pth '
                                      'in the exp dir if load_model is empty.')

        # system
        self.parser.add_argument('--gpus',
                                 default='0',  # 0, 5, 6
                                 help='-1 for CPU, use comma for multiple gpus')
        self.parser.add_argument('--num_workers',
                                 type=int,
                                 default=8,  # 8, 6, 4
                                 help='dataloader threads. 0 for single-thread.')
        self.parser.add_argument('--not_cuda_benchmark', action='store_true',
                                 help='disable when the input size is not fixed.')
        self.parser.add_argument('--seed', type=int, default=317,
                                 help='random seed')  # from CornerNet
        self.parser.add_argument('--gen-scale',
                                 type=bool,
                                 default=True,
                                 help='Whether to generate multi-scales')
        self.parser.add_argument('--is_debug',
                                 type=bool,
                                 default=False,  # 是否使用多线程加载数据, default: False
                                 help='whether in debug mode or not')  # debug模式下只能使用单进程

        # log
        self.parser.add_argument('--print_iter', type=int, default=0,
                                 help='disable progress bar and print to screen.')
        self.parser.add_argument('--hide_data_time', action='store_true',
                                 help='not display time during training.')
        self.parser.add_argument('--save_all', action='store_true',
                                 help='save model to disk every 5 epochs.')
        self.parser.add_argument('--metric', default='loss',
                                 help='main metric to save best model')
        self.parser.add_argument('--vis_thresh', type=float, default=0.5,
                                 help='visualization threshold.')

        # model: backbone and so on...
        self.parser.add_argument('--arch',
                                 default='dla_34',
                                 help='model architecture. Currently tested'
                                      'resdcn_18 |resdcn_34 | resdcn_50 | resfpndcn_34 |'
                                      'dla_34 | hrnet_32 | hrnet_18 | cspdarknet_53')
        self.parser.add_argument('--head_conv',
                                 type=int,
                                 default=-1,
                                 help='conv layer channels for output head'
                                      '0 for no conv layer'
                                      '-1 for default setting: '
                                      '256 for resnets and 256 for dla.')
        self.parser.add_argument('--down_ratio',
                                 type=int,
                                 default=4,  # 输出特征图的下采样率 H=H_image/4 and W=W_image/4
                                 help='output stride. Currently only supports 4.')
        
        self.parser.add_argument('--seg_feat_channel', default=8, type=int, help='.')
        

        # input
        self.parser.add_argument('--input_res',
                                 type=int,
                                 default=-1,
                                 help='input height and width. -1 for default from '
                                      'dataset. Will be overriden by input_h | input_w')
        self.parser.add_argument('--input_h',
                                 type=int,
                                 default=-1,
                                 help='input height. -1 for default from dataset.')
        self.parser.add_argument('--input_w',
                                 type=int,
                                 default=-1,
                                 help='input width. -1 for default from dataset.')

        # train
        self.parser.add_argument('--lr',
                                 type=float,
                                 default=7e-4,  # 1e-4, 7e-5, 5e-5, 3e-5
                                 help='learning rate for batch size 32.')
        self.parser.add_argument('--lr_step',
                                 type=str,
                                 default='10, 20',
                                 help='drop learning rate by 10.')
        self.parser.add_argument('--num_epochs',
                                 type=int,
                                 default=30,  # 30, 10, 3, 1
                                 help='total training epochs.')
        self.parser.add_argument('--batch_size',
                                 type=int,
                                 default=8,  # 18, 16, 14, 12, 10, 8, 4
                                 help='batch size')

        self.parser.add_argument('--master_batch_size', type=int, default=-1,
                                 help='batch size on the master gpu.')
        self.parser.add_argument('--num_iters', type=int, default=-1,
                                 help='default: #samples / batch_size.')
        self.parser.add_argument('--val_intervals', type=int, default=5,
                                 help='number of epochs to run validation.')
        self.parser.add_argument('--trainval',
                                 action='store_true',
                                 help='include validation in training and '
                                      'test on test set')

        # test
        self.parser.add_argument('--K',
                                 type=int,
                                 default=200,  # 128
                                 help='max number of output objects.')  # 一张图输出检测目标最大数量
        self.parser.add_argument('--not_prefetch_test',
                                 action='store_true',
                                 help='not use parallal data pre-processing.')
        self.parser.add_argument('--fix_res',
                                 action='store_true',
                                 help='fix testing resolution or keep '
                                      'the original resolution')
        self.parser.add_argument('--keep_res',
                                 action='store_true',
                                 help='keep the original resolution'
                                      ' during validation.')
        # tracking
        # tracking
        self.parser.add_argument(
            '--test_uavdt', default=False, help='test_visdrone')
        self.parser.add_argument(
            '--test_visdrone', default=True, help='test_visdrone')

        self.parser.add_argument(
            '--conf_thres',
            type=float,
            default=0.4,  # 0.6, 0.4
            help='confidence thresh for tracking')  # heat-map置信度阈值

        self.parser.add_argument('--det_thres',
                                 type=float,
                                 default=0.3,
                                 help='confidence thresh for detection')

        self.parser.add_argument('--nms_thres',
                                 type=float,
                                 default=0.4,
                                 help='iou thresh for nms')

        self.parser.add_argument('--track_buffer',
                                 type=int,
                                 default=30,  # 30
                                 help='tracking buffer')
        self.parser.add_argument('--min-box-area',
                                 type=float,
                                 default=100,
                                 help='filter out tiny boxes')

        # Geo-AMOT v1. Disabled by default so the tracker exactly follows the
        # original AMOT path unless --use_geo_prior is provided.
        self.parser.add_argument('--use_geo_prior',
                                 action='store_true',
                                 help='enable training-free geometry-aware motion prior')
        self.parser.add_argument('--geo_cache_dir',
                                 type=str,
                                 default='',
                                 help='offline depth/pose cache root')
        self.parser.add_argument('--geo_intrinsics_file',
                                 type=str,
                                 default='',
                                 help='camera intrinsics json/txt; see docs/geo_amot_v1.md')
        self.parser.add_argument('--geo_allow_approx_intrinsics',
                                 action='store_true',
                                 help='allow approximate K when intrinsics file is missing')
        self.parser.add_argument('--geo_lambda',
                                 type=float,
                                 default=0.7,
                                 help='base weight for B_geo in B_prior fusion')
        self.parser.add_argument('--geo_min_conf',
                                 type=float,
                                 default=0.2,
                                 help='minimum geometry confidence before using B_geo')
        self.parser.add_argument('--geo_bottom_strip_ratio',
                                 type=float,
                                 default=0.2,
                                 help='lower bbox ratio used for bottom strip median depth')
        self.parser.add_argument('--geo_min_depth_valid_ratio',
                                 type=float,
                                 default=0.3,
                                 help='minimum valid depth ratio in sampled patch')
        self.parser.add_argument('--geo_center_patch_ratio',
                                 type=float,
                                 default=0.2,
                                 help='center patch ratio used only as depth fallback')
        self.parser.add_argument('--geo_depth_ema_alpha',
                                 type=float,
                                 default=0.7,
                                 help='EMA factor for per-track fallback depth')
        self.parser.add_argument('--geo_max_reproj_dist',
                                 type=float,
                                 default=250.0,
                                 help='maximum allowed anchor reprojection motion in pixels')
        self.parser.add_argument('--geo_max_scale_change',
                                 type=float,
                                 default=1.8,
                                 help='clip ratio for geometry scale update')
        self.parser.add_argument('--geo_use_pose_metadata_quality',
                                 action='store_true',
                                 help='gate pose cache by pose_metadata.json quality fields')
        self.parser.add_argument('--geo_pose_min_inliers',
                                 type=float,
                                 default=0.0,
                                 help='minimum recoverPose inliers required when metadata quality is enabled')
        self.parser.add_argument('--geo_pose_min_inlier_ratio',
                                 type=float,
                                 default=0.0,
                                 help='minimum pose inlier ratio required when metadata quality is enabled')
        self.parser.add_argument('--geo_pose_quality_inliers',
                                 type=float,
                                 default=80.0,
                                 help='inlier count mapped to pose quality 1.0')
        self.parser.add_argument('--geo_pose_quality_inlier_ratio',
                                 type=float,
                                 default=0.03,
                                 help='inlier ratio mapped to pose quality 1.0')
        self.parser.add_argument('--geo_debug',
                                 action='store_true',
                                 help='print geometry prior debug statistics')
        self.parser.add_argument('--geo_strict_quality_gate',
                                 action='store_true',
                                 help='hard-gate geometry packets using pose metadata quality')
        self.parser.add_argument('--geo_hard_min_inliers',
                                 type=float,
                                 default=0.0,
                                 help='hard minimum pose inliers for geometry packet validity')
        self.parser.add_argument('--geo_hard_min_inlier_ratio',
                                 type=float,
                                 default=0.0,
                                 help='hard minimum pose inlier ratio for geometry packet validity')
        self.parser.add_argument('--geo_hard_min_grid_coverage',
                                 type=float,
                                 default=0.0,
                                 help='hard minimum pose match grid coverage for geometry packet validity')
        self.parser.add_argument('--geo_max_kf_center_dist',
                                 type=float,
                                 default=0.0,
                                 help='maximum allowed distance between geo and KF bbox centers; 0 disables')
        self.parser.add_argument('--geo_max_area_ratio',
                                 type=float,
                                 default=0.0,
                                 help='maximum allowed geo/KF bbox area ratio; 0 disables')
        self.parser.add_argument('--geo_adaptive_gate',
                                 action='store_true',
                                 help='soft-weight geometry by pose/depth quality instead of fixed lambda')
        self.parser.add_argument('--geo_adaptive_min_pose_quality',
                                 type=float,
                                 default=0.15,
                                 help='fallback to KF below this adaptive pose quality')
        self.parser.add_argument('--geo_adaptive_high_pose_quality',
                                 type=float,
                                 default=0.7,
                                 help='pose quality value mapped to full geo_lambda')
        self.parser.add_argument('--geo_adaptive_min_lambda',
                                 type=float,
                                 default=0.15,
                                 help='minimum geo blend weight for medium-quality adaptive gate')
        self.parser.add_argument('--use_gmc',
                                 action='store_true',
                                 help='enable opt-gated 2D global motion compensation baseline')
        self.parser.add_argument('--gmc_method',
                                 type=str,
                                 default='sparseOptFlow',
                                 help='GMC method: sparseOptFlow, orb, sift, ecc, none')
        self.parser.add_argument('--gmc_downscale',
                                 type=int,
                                 default=2,
                                 help='downscale factor for GMC frame alignment')
        self.parser.add_argument('--gmc_debug',
                                 action='store_true',
                                 help='print GMC warp matrix diagnostics')
        self.parser.add_argument('--association_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for prior-to-assignment diagnostics')
        self.parser.add_argument('--use_flow_moe', '--use-flow-moe',
                                 dest='use_flow_moe',
                                 action='store_true',
                                 help='enable opt-in Flow-MoE-AMOT 2D motion expert router')
        self.parser.add_argument('--flow_moe_debug', '--flow-moe-debug',
                                 dest='flow_moe_debug',
                                 action='store_true',
                                 help='print Flow-MoE routing diagnostics')
        self.parser.add_argument('--flow_moe_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for Flow-MoE per-frame routing diagnostics')
        self.parser.add_argument('--use_flow_moe_rerank', '--use-flow-moe-rerank',
                                 dest='use_flow_moe_rerank',
                                 action='store_true',
                                 help='enable ambiguity-aware Flow-MoE cost rerank on top of old stable prior')
        self.parser.add_argument('--use_conflict_moe', '--use-conflict-moe',
                                 dest='use_conflict_moe',
                                 action='store_true',
                                 help='enable Conflict-Aware Assignment MoE on top of old stable cost')
        self.parser.add_argument('--use_conflict_cost_refiner', '--use-conflict-cost-refiner',
                                 dest='use_conflict_cost_refiner',
                                 action='store_true',
                                 help='enable tracker-agnostic Conflict-MoE pre-assignment cost refiner')
        self.parser.add_argument('--conflict_cost_refiner_debug', '--conflict-cost-refiner-debug',
                                 dest='conflict_cost_refiner_debug',
                                 action='store_true',
                                 help='write Conflict-MoE cost refiner debug CSV')
        self.parser.add_argument('--conflict_cost_refiner_debug_file', '--conflict-cost-refiner-debug-file',
                                 dest='conflict_cost_refiner_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for Conflict-MoE cost refiner debug')
        self.parser.add_argument('--conflict_cost_tau_gap', '--conflict-cost-tau-gap',
                                 dest='conflict_cost_tau_gap',
                                 type=float,
                                 default=0.05,
                                 help='top1-top2 gap threshold for conflict cost refiner')
        self.parser.add_argument('--conflict_cost_close_gap', '--conflict-cost-close-gap',
                                 dest='conflict_cost_close_gap',
                                 type=float,
                                 default=0.03,
                                 help='near-tie cost window for conflict cost refiner')
        self.parser.add_argument('--conflict_cost_max_component_tracks', '--conflict-cost-max-component-tracks',
                                 dest='conflict_cost_max_component_tracks',
                                 type=int,
                                 default=5,
                                 help='maximum tracks in a conflict cost component')
        self.parser.add_argument('--conflict_cost_max_component_dets', '--conflict-cost-max-component-dets',
                                 dest='conflict_cost_max_component_dets',
                                 type=int,
                                 default=6,
                                 help='maximum detections in a conflict cost component')
        self.parser.add_argument('--conflict_cost_base_alpha', '--conflict-cost-base-alpha',
                                 dest='conflict_cost_base_alpha',
                                 type=float,
                                 default=0.85,
                                 help='base alpha for Conflict-MoE cost delta')
        self.parser.add_argument('--conflict_cost_max_delta', '--conflict-cost-max-delta',
                                 dest='conflict_cost_max_delta',
                                 type=float,
                                 default=0.25,
                                 help='absolute maximum Conflict-MoE cost delta')
        self.parser.add_argument('--conflict_cost_min_expert_conf', '--conflict-cost-min-expert-conf',
                                 dest='conflict_cost_min_expert_conf',
                                 type=float,
                                 default=0.20,
                                 help='minimum motion expert confidence for cost refinement')
        self.parser.add_argument('--conflict_cost_max_modified_rows_per_frame', '--conflict-cost-max-modified-rows-per-frame',
                                 dest='conflict_cost_max_modified_rows_per_frame',
                                 type=int,
                                 default=128,
                                 help='maximum rows modified by conflict cost refiner per frame')
        self.parser.add_argument('--conflict_cost_expert_mode', '--conflict-cost-expert-mode',
                                 dest='conflict_cost_expert_mode',
                                 type=str,
                                 default='full',
                                 help='Conflict cost expert mode: full, global_only, residual_only, safe_only')
        self.parser.add_argument('--use_stage_aware_conflict_moe', '--use-stage-aware-conflict-moe',
                                 dest='use_stage_aware_conflict_moe',
                                 action='store_true',
                                 default=False,
                                 help='enable Stage-Aware Conflict-MoE v2 cost refiner')
        self.parser.add_argument('--stage_aware_conflict_debug', '--stage-aware-conflict-debug',
                                 dest='stage_aware_conflict_debug',
                                 action='store_true',
                                 default=False,
                                 help='write Stage-Aware Conflict-MoE debug CSV')
        self.parser.add_argument('--stage_aware_conflict_debug_file', '--stage-aware-conflict-debug-file',
                                 dest='stage_aware_conflict_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for Stage-Aware Conflict-MoE debug')
        self.parser.add_argument('--stage_aware_stages', '--stage-aware-stages',
                                 dest='stage_aware_stages',
                                 type=str,
                                 default='first,second,unconfirmed',
                                 help='comma-separated enabled stage names')
        self.parser.add_argument('--stage_aware_enable_first', '--stage-aware-enable-first',
                                 dest='stage_aware_enable_first',
                                 action='store_true',
                                 default=True,
                                 help='enable stage-aware refiner for first association')
        self.parser.add_argument('--no_stage_aware_enable_first', '--no-stage-aware-enable-first',
                                 dest='stage_aware_enable_first',
                                 action='store_false',
                                 help='disable stage-aware refiner for first association')
        self.parser.add_argument('--stage_aware_enable_second', '--stage-aware-enable-second',
                                 dest='stage_aware_enable_second',
                                 action='store_true',
                                 default=False,
                                 help='enable stage-aware refiner for second association')
        self.parser.add_argument('--stage_aware_enable_unconfirmed', '--stage-aware-enable-unconfirmed',
                                 dest='stage_aware_enable_unconfirmed',
                                 action='store_true',
                                 default=False,
                                 help='enable stage-aware refiner for unconfirmed association')
        self.parser.add_argument('--stage_aware_first_alpha', '--stage-aware-first-alpha',
                                 dest='stage_aware_first_alpha',
                                 type=float,
                                 default=0.30,
                                 help='base alpha for first-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_first_max_delta', '--stage-aware-first-max-delta',
                                 dest='stage_aware_first_max_delta',
                                 type=float,
                                 default=0.15,
                                 help='delta cap for first-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_first_min_conflict', '--stage-aware-first-min-conflict',
                                 dest='stage_aware_first_min_conflict',
                                 type=float,
                                 default=0.20,
                                 help='minimum conflict score for first-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_second_alpha', '--stage-aware-second-alpha',
                                 dest='stage_aware_second_alpha',
                                 type=float,
                                 default=0.10,
                                 help='base alpha for second-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_second_max_delta', '--stage-aware-second-max-delta',
                                 dest='stage_aware_second_max_delta',
                                 type=float,
                                 default=0.05,
                                 help='delta cap for second-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_second_min_conflict', '--stage-aware-second-min-conflict',
                                 dest='stage_aware_second_min_conflict',
                                 type=float,
                                 default=0.40,
                                 help='minimum conflict score for second-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_unconfirmed_alpha', '--stage-aware-unconfirmed-alpha',
                                 dest='stage_aware_unconfirmed_alpha',
                                 type=float,
                                 default=0.05,
                                 help='base alpha for unconfirmed-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_unconfirmed_max_delta', '--stage-aware-unconfirmed-max-delta',
                                 dest='stage_aware_unconfirmed_max_delta',
                                 type=float,
                                 default=0.03,
                                 help='delta cap for unconfirmed-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_unconfirmed_min_conflict', '--stage-aware-unconfirmed-min-conflict',
                                 dest='stage_aware_unconfirmed_min_conflict',
                                 type=float,
                                 default=0.60,
                                 help='minimum conflict score for unconfirmed-stage Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_min_det_score', '--stage-aware-min-det-score',
                                 dest='stage_aware_min_det_score',
                                 type=float,
                                 default=0.25,
                                 help='minimum detection score for Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_max_modified_rows_per_frame', '--stage-aware-max-modified-rows-per-frame',
                                 dest='stage_aware_max_modified_rows_per_frame',
                                 type=int,
                                 default=64,
                                 help='maximum modified rows per frame for Stage-Aware Conflict-MoE')
        self.parser.add_argument('--stage_aware_safe_bias', '--stage-aware-safe-bias',
                                 dest='stage_aware_safe_bias',
                                 type=str,
                                 default='normal',
                                 help='safe bias for first stage: normal, high, very_high')
        self.parser.add_argument('--stage_aware_expert_mode', '--stage-aware-expert-mode',
                                 dest='stage_aware_expert_mode',
                                 type=str,
                                 default='full',
                                 help='stage-aware expert mode: full, global_only, residual_only, safe_only')
        self.parser.add_argument('--stage_aware_use_flow_cue', '--stage-aware-use-flow-cue',
                                 dest='stage_aware_use_flow_cue',
                                 action='store_true',
                                 default=False,
                                 help='use flow confidence only as a router/debug cue')
        self.parser.add_argument('--stage_aware_flow_cue_debug', '--stage-aware-flow-cue-debug',
                                 dest='stage_aware_flow_cue_debug',
                                 action='store_true',
                                 default=False,
                                 help='keep extra flow-cue debug for Stage-Aware Conflict-MoE')
        self.parser.add_argument('--use_motion_source_moe', '--use-motion-source-moe',
                                 dest='use_motion_source_moe',
                                 action='store_true',
                                 help='enable Optical-Flow-Guided Motion-Source MoE in first association')
        self.parser.add_argument('--motion_moe_debug', '--motion-moe-debug',
                                 dest='motion_moe_debug',
                                 action='store_true',
                                 help='write Motion-Source MoE debug CSV')
        self.parser.add_argument('--motion_moe_debug_file', '--motion-moe-debug-file',
                                 dest='motion_moe_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for Motion-Source MoE debug')
        self.parser.add_argument('--motion_moe_mode', '--motion-moe-mode',
                                 dest='motion_moe_mode',
                                 type=str,
                                 default='full',
                                 help='Motion-Source MoE mode: full, kf_only, camera_only, local_only, safe_only')
        self.parser.add_argument('--motion_moe_routing', '--motion-moe-routing',
                                 dest='motion_moe_routing',
                                 type=str,
                                 default='top1',
                                 help='Motion-Source MoE routing mode')
        self.parser.add_argument('--motion_moe_base_alpha', '--motion-moe-base-alpha',
                                 dest='motion_moe_base_alpha',
                                 type=float,
                                 default=0.5,
                                 help='base alpha for Motion-Source MoE blending')
        self.parser.add_argument('--motion_moe_alpha_max', '--motion-moe-alpha-max',
                                 dest='motion_moe_alpha_max',
                                 type=float,
                                 default=0.7,
                                 help='maximum alpha for Motion-Source MoE blending')
        self.parser.add_argument('--motion_moe_global_min_conf', '--motion-moe-global-min-conf',
                                 dest='motion_moe_global_min_conf',
                                 type=float,
                                 default=0.45,
                                 help='minimum global motion confidence')
        self.parser.add_argument('--motion_moe_global_min_inlier_ratio', '--motion-moe-global-min-inlier-ratio',
                                 dest='motion_moe_global_min_inlier_ratio',
                                 type=float,
                                 default=0.35,
                                 help='minimum global affine inlier ratio')
        self.parser.add_argument('--motion_moe_global_min_coverage', '--motion-moe-global-min-coverage',
                                 dest='motion_moe_global_min_coverage',
                                 type=float,
                                 default=0.20,
                                 help='minimum global affine spatial coverage')
        self.parser.add_argument('--motion_moe_global_max_reproj_error', '--motion-moe-global-max-reproj-error',
                                 dest='motion_moe_global_max_reproj_error',
                                 type=float,
                                 default=4.0,
                                 help='maximum global affine reprojection error')
        self.parser.add_argument('--motion_moe_local_min_conf', '--motion-moe-local-min-conf',
                                 dest='motion_moe_local_min_conf',
                                 type=float,
                                 default=0.45,
                                 help='minimum local residual confidence')
        self.parser.add_argument('--motion_moe_local_min_points', '--motion-moe-local-min-points',
                                 dest='motion_moe_local_min_points',
                                 type=int,
                                 default=6,
                                 help='minimum local LK points')
        self.parser.add_argument('--motion_moe_local_min_direction_consistency', '--motion-moe-local-min-direction-consistency',
                                 dest='motion_moe_local_min_direction_consistency',
                                 type=float,
                                 default=0.45,
                                 help='minimum local residual direction consistency')
        self.parser.add_argument('--motion_moe_local_min_residual_mag', '--motion-moe-local-min-residual-mag',
                                 dest='motion_moe_local_min_residual_mag',
                                 type=float,
                                 default=1.0,
                                 help='minimum local residual magnitude in pixels')
        self.parser.add_argument('--motion_moe_stable_gap', '--motion-moe-stable-gap',
                                 dest='motion_moe_stable_gap',
                                 type=float,
                                 default=0.15,
                                 help='top1-top2 gap above which C_IOU is treated as stable')
        self.parser.add_argument('--motion_moe_stable_cost', '--motion-moe-stable-cost',
                                 dest='motion_moe_stable_cost',
                                 type=float,
                                 default=0.25,
                                 help='top1 C_IOU below which C_IOU is treated as stable')
        self.parser.add_argument('--motion_moe_exclude_foreground', '--motion-moe-exclude-foreground',
                                 dest='motion_moe_exclude_foreground',
                                 action='store_true',
                                 default=True,
                                 help='exclude track/detection boxes from global LK features')
        self.parser.add_argument('--no_motion_moe_exclude_foreground', '--no-motion-moe-exclude-foreground',
                                 dest='motion_moe_exclude_foreground',
                                 action='store_false',
                                 help='do not exclude foreground for global LK features')
        self.parser.add_argument('--motion_moe_foreground_dilation', '--motion-moe-foreground-dilation',
                                 dest='motion_moe_foreground_dilation',
                                 type=int,
                                 default=8,
                                 help='foreground mask dilation for global LK features')
        self.parser.add_argument('--motion_moe_min_track_area', '--motion-moe-min-track-area',
                                 dest='motion_moe_min_track_area',
                                 type=float,
                                 default=64.0,
                                 help='minimum track area before allowing non-safe MoE routing')
        self.parser.add_argument('--motion_moe_small_object_safe', '--motion-moe-small-object-safe',
                                 dest='motion_moe_small_object_safe',
                                 action='store_true',
                                 default=True,
                                 help='route very small objects to safe_keep_old')
        self.parser.add_argument('--no_motion_moe_small_object_safe', '--no-motion-moe-small-object-safe',
                                 dest='motion_moe_small_object_safe',
                                 action='store_false',
                                 help='allow Motion-Source MoE on very small objects')
        self.parser.add_argument('--motion_moe_probe_flow', '--motion-moe-probe-flow',
                                 dest='motion_moe_probe_flow',
                                 action='store_true',
                                 help='compute flow/routing debug but force alpha=0 for probe-only tracking')
        self.parser.add_argument('--motion_moe_enable_agreement_gate', '--motion-moe-enable-agreement-gate',
                                 dest='motion_moe_enable_agreement_gate',
                                 action='store_true',
                                 default=False,
                                 help='enable Motion-Source MoE v1.1 AMOT agreement gate')
        self.parser.add_argument('--motion_moe_v11_debug', '--motion-moe-v11-debug',
                                 dest='motion_moe_v11_debug',
                                 action='store_true',
                                 default=False,
                                 help='enable additional Motion-Source MoE v1.1 debug fields')
        self.parser.add_argument('--motion_moe_uni_gap_thresh', '--motion-moe-uni-gap-thresh',
                                 dest='motion_moe_uni_gap_thresh',
                                 type=float,
                                 default=0.05,
                                 help='C_uni top1-top2 gap threshold for v1.1 uncertainty gate')
        self.parser.add_argument('--motion_moe_iou_gap_thresh', '--motion-moe-iou-gap-thresh',
                                 dest='motion_moe_iou_gap_thresh',
                                 type=float,
                                 default=0.05,
                                 help='C_IOU top1-top2 gap threshold for v1.1 uncertainty gate')
        self.parser.add_argument('--motion_moe_topk_agreement', '--motion-moe-topk-agreement',
                                 dest='motion_moe_topk_agreement',
                                 type=int,
                                 default=3,
                                 help='top-k candidate set for v1.1 expert-AMOT agreement')
        self.parser.add_argument('--motion_moe_min_det_score', '--motion-moe-min-det-score',
                                 dest='motion_moe_min_det_score',
                                 type=float,
                                 default=0.25,
                                 help='minimum expert top1 detection score for v1.1 agreement gate')
        self.parser.add_argument('--motion_moe_delta_max', '--motion-moe-delta-max',
                                 dest='motion_moe_delta_max',
                                 type=float,
                                 default=1.0,
                                 help='per-entry max absolute C_expert-C_IOU delta; default preserves v1.0')
        self.parser.add_argument('--motion_moe_camera_alpha_max', '--motion-moe-camera-alpha-max',
                                 dest='motion_moe_camera_alpha_max',
                                 type=float,
                                 default=None,
                                 help='optional camera expert alpha cap')
        self.parser.add_argument('--motion_moe_local_alpha_max', '--motion-moe-local-alpha-max',
                                 dest='motion_moe_local_alpha_max',
                                 type=float,
                                 default=None,
                                 help='optional local expert alpha cap')
        self.parser.add_argument('--motion_moe_require_app_agreement', '--motion-moe-require-app-agreement',
                                 dest='motion_moe_require_app_agreement',
                                 action='store_true',
                                 default=False,
                                 help='require expert top1 to be in C_App top-k for v1.1 gate')
        self.parser.add_argument('--motion_moe_require_uni_agreement', '--motion-moe-require-uni-agreement',
                                 dest='motion_moe_require_uni_agreement',
                                 action='store_true',
                                 default=False,
                                 help='require expert top1 to be in C_uni top-k for v1.1 gate')
        self.parser.add_argument('--use_conflict_refiner', '--use-conflict-refiner',
                                 dest='use_conflict_refiner',
                                 action='store_true',
                                 help='enable tracker-agnostic Conflict-MoE local reassignment refiner')
        self.parser.add_argument('--conflict_refiner_debug', '--conflict-refiner-debug',
                                 dest='conflict_refiner_debug',
                                 action='store_true',
                                 help='write Conflict-MoE local reassignment debug CSV')
        self.parser.add_argument('--conflict_refiner_debug_file', '--conflict-refiner-debug-file',
                                 dest='conflict_refiner_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for Conflict-MoE local reassignment debug')
        self.parser.add_argument('--conflict_refiner_stage', '--conflict-refiner-stage',
                                 dest='conflict_refiner_stage',
                                 type=str,
                                 default='first',
                                 help='association stage refined by Conflict Refiner; v1 supports first')
        self.parser.add_argument('--conflict_refiner_safe_mode', '--conflict-refiner-safe-mode',
                                 dest='conflict_refiner_safe_mode',
                                 type=str,
                                 default='strict',
                                 help='Conflict Refiner safety mode: all_safe, strict, normal, loose')
        self.parser.add_argument('--conflict_refiner_max_subgraph_size', '--conflict-refiner-max-subgraph-size',
                                 dest='conflict_refiner_max_subgraph_size',
                                 type=int,
                                 default=5,
                                 help='maximum tracks in a local conflict subgraph')
        self.parser.add_argument('--conflict_refiner_max_det_size', '--conflict-refiner-max-det-size',
                                 dest='conflict_refiner_max_det_size',
                                 type=int,
                                 default=6,
                                 help='maximum detections in a local conflict subgraph')
        self.parser.add_argument('--conflict_refiner_min_cost_gain', '--conflict-refiner-min-cost-gain',
                                 dest='conflict_refiner_min_cost_gain',
                                 type=float,
                                 default=0.001,
                                 help='minimum local cost improvement required to accept reassignment')
        self.parser.add_argument('--conflict_refiner_protect_high_confidence', '--conflict-refiner-protect-high-confidence',
                                 dest='conflict_refiner_protect_high_confidence',
                                 action='store_true',
                                 default=True,
                                 help='protect high-confidence old stable matches')
        self.parser.add_argument('--no_conflict_refiner_protect_high_confidence', '--no-conflict-refiner-protect-high-confidence',
                                 dest='conflict_refiner_protect_high_confidence',
                                 action='store_false',
                                 help='disable high-confidence old stable match protection')
        self.parser.add_argument('--conflict_refiner_max_changes_per_frame', '--conflict-refiner-max-changes-per-frame',
                                 dest='conflict_refiner_max_changes_per_frame',
                                 type=int,
                                 default=4,
                                 help='maximum accepted local assignment changes per frame')
        self.parser.add_argument('--conflict_refiner_edge_cost_threshold', '--conflict-refiner-edge-cost-threshold',
                                 dest='conflict_refiner_edge_cost_threshold',
                                 type=float,
                                 default=0.6,
                                 help='maximum base cost for conflict graph edges')
        self.parser.add_argument('--conflict_refiner_gap_tau', '--conflict-refiner-gap-tau',
                                 dest='conflict_refiner_gap_tau',
                                 type=float,
                                 default=0.05,
                                 help='top1-top2 gap threshold for conflict graph rows')
        self.parser.add_argument('--conflict_refiner_close_tau', '--conflict-refiner-close-tau',
                                 dest='conflict_refiner_close_tau',
                                 type=float,
                                 default=0.03,
                                 help='near-tie cost window for conflict graph rows')
        self.parser.add_argument('--conflict_refiner_high_conf_score', '--conflict-refiner-high-conf-score',
                                 dest='conflict_refiner_high_conf_score',
                                 type=float,
                                 default=0.65,
                                 help='detection score threshold for high-confidence old match protection')
        self.parser.add_argument('--conflict_refiner_high_conf_cost', '--conflict-refiner-high-conf-cost',
                                 dest='conflict_refiner_high_conf_cost',
                                 type=float,
                                 default=0.25,
                                 help='cost threshold for high-confidence old match protection')
        self.parser.add_argument('--conflict_refiner_ablation', '--conflict-refiner-ablation',
                                 dest='conflict_refiner_ablation',
                                 type=str,
                                 default='full',
                                 help='Conflict Refiner ablation: full, no_delta, global_only, residual_only')
        self.parser.add_argument('--conflict_refiner_disable_safety', '--conflict-refiner-disable-safety',
                                 dest='conflict_refiner_disable_safety',
                                 action='store_true',
                                 help='disable Safety Verifier for ablation only')
        self.parser.add_argument('--conflict_moe_debug_file',
                                 type=str,
                                 default='',
                                 help='optional CSV path for conflict MoE assignment diagnostics')
        self.parser.add_argument('--conflict_moe_gap_tau',
                                 type=float,
                                 default=0.05,
                                 help='base top1-top2 cost gap threshold for conflict MoE')
        self.parser.add_argument('--conflict_moe_close_tau',
                                 type=float,
                                 default=0.03,
                                 help='near-tie candidate cost window for conflict MoE')
        self.parser.add_argument('--conflict_moe_topk',
                                 type=int,
                                 default=5,
                                 help='top-k window for close candidate count normalization')
        self.parser.add_argument('--conflict_moe_min_conf',
                                 type=float,
                                 default=0.20,
                                 help='minimum motion expert confidence for conflict MoE intervention')
        self.parser.add_argument('--conflict_moe_min_expert_gap',
                                 type=float,
                                 default=0.03,
                                 help='minimum motion expert top1-top2 score gap for conflict MoE intervention')
        self.parser.add_argument('--conflict_moe_residual_gain_threshold',
                                 type=float,
                                 default=0.12,
                                 help='minimum residual gain for local residual assignment expert')
        self.parser.add_argument('--conflict_moe_max_alpha',
                                 type=float,
                                 default=0.85,
                                 help='maximum alpha for conflict expert cost delta')
        self.parser.add_argument('--conflict_moe_max_delta',
                                 type=float,
                                 default=0.25,
                                 help='maximum positive candidate-level cost delta')
        self.parser.add_argument('--conflict_moe_min_delta',
                                 type=float,
                                 default=-0.25,
                                 help='maximum negative candidate-level cost delta')
        self.parser.add_argument('--conflict_moe_top1_bonus',
                                 type=float,
                                 default=0.035,
                                 help='extra negative cost bonus for selected expert top1 candidate')
        self.parser.add_argument('--use_conflict_delta_shaping', '--use-conflict-delta-shaping',
                                 dest='use_conflict_delta_shaping',
                                 action='store_true',
                                 help='enable opt-in candidate-level delta shaping for Conflict-MoE')
        self.parser.add_argument('--conflict_delta_shape_strength',
                                 type=float,
                                 default=0.0,
                                 help='strength of leverage-aware delta shaping')
        self.parser.add_argument('--conflict_delta_shape_old_top1_push',
                                 type=float,
                                 default=0.0,
                                 help='positive cost push applied to old top1 in high-leverage candidate moves')
        self.parser.add_argument('--conflict_delta_shape_low_leverage_scale',
                                 type=float,
                                 default=1.0,
                                 help='scale for low-leverage conflict deltas')
        self.parser.add_argument('--conflict_delta_shape_max_delta',
                                 type=float,
                                 default=0.25,
                                 help='absolute delta clip after shaping')
        self.parser.add_argument('--use_conflict_value_gate', '--use-conflict-value-gate',
                                 dest='use_conflict_value_gate',
                                 action='store_true',
                                 help='enable value-aware v2 gate for Conflict-MoE')
        self.parser.add_argument('--value_gate_debug', '--value-gate-debug',
                                 dest='value_gate_debug',
                                 action='store_true',
                                 help='record value-aware gate decision diagnostics')
        self.parser.add_argument('--value_tau_vulnerable_gap',
                                 type=float,
                                 default=0.20,
                                 help='base top1-top2 gap threshold for value-gate vulnerability')
        self.parser.add_argument('--value_tau_expert_conf',
                                 type=float,
                                 default=0.35,
                                 help='minimum expert confidence for value-aware conflict gate')
        self.parser.add_argument('--value_tau_expert_gap',
                                 type=float,
                                 default=0.05,
                                 help='minimum motion expert score gap for value-aware conflict gate')
        self.parser.add_argument('--value_tau_delta_norm',
                                 type=float,
                                 default=0.035,
                                 help='minimum candidate-level delta norm for value-aware conflict gate')
        self.parser.add_argument('--value_tau_residual_mag',
                                 type=float,
                                 default=0.35,
                                 help='minimum local residual magnitude for residual value gate')
        self.parser.add_argument('--value_tau_direction_consistency',
                                 type=float,
                                 default=0.55,
                                 help='minimum direction consistency for residual value gate')
        self.parser.add_argument('--value_enable_no_effect_filter',
                                 action='store_true',
                                 default=True,
                                 help='enable no-effect likelihood filter for value-aware gate')
        self.parser.add_argument('--no_value_enable_no_effect_filter',
                                 dest='value_enable_no_effect_filter',
                                 action='store_false',
                                 help='disable no-effect likelihood filter for value-aware gate')
        self.parser.add_argument('--value_enable_harm_avoidance',
                                 action='store_true',
                                 default=True,
                                 help='enable harm avoidance checks for value-aware gate')
        self.parser.add_argument('--no_value_enable_harm_avoidance',
                                 dest='value_enable_harm_avoidance',
                                 action='store_false',
                                 help='disable harm avoidance checks for value-aware gate')
        self.parser.add_argument('--use_conflict_value_gate_v21', '--use-conflict-value-gate-v21',
                                 dest='use_conflict_value_gate_v21',
                                 action='store_true',
                                 help='enable soft value-aware v2.1 gate for Conflict-MoE')
        self.parser.add_argument('--value21_debug', '--value21-debug',
                                 dest='value21_debug',
                                 action='store_true',
                                 help='record soft value-gate v2.1 diagnostics')
        self.parser.add_argument('--value21_hard_min_conf',
                                 type=float,
                                 default=0.15,
                                 help='hard minimum expert confidence for value-gate v2.1')
        self.parser.add_argument('--value21_hard_min_delta',
                                 type=float,
                                 default=0.005,
                                 help='hard minimum delta norm for value-gate v2.1')
        self.parser.add_argument('--value21_score_threshold',
                                 type=float,
                                 default=0.18,
                                 help='minimum soft value score for v2.1 intervention')
        self.parser.add_argument('--value21_alpha_min_scale',
                                 type=float,
                                 default=0.35,
                                 help='minimum retained alpha scale after v2.1 soft gate')
        self.parser.add_argument('--value21_alpha_max_scale',
                                 type=float,
                                 default=1.0,
                                 help='maximum retained alpha scale after v2.1 soft gate')
        self.parser.add_argument('--value21_enable_soft_no_effect_penalty',
                                 action='store_true',
                                 default=True,
                                 help='enable soft no-effect risk penalty for v2.1')
        self.parser.add_argument('--no_value21_enable_soft_no_effect_penalty',
                                 dest='value21_enable_soft_no_effect_penalty',
                                 action='store_false',
                                 help='disable soft no-effect risk penalty for v2.1')
        self.parser.add_argument('--value21_enable_soft_harm_penalty',
                                 action='store_true',
                                 default=True,
                                 help='enable soft harm risk penalty for v2.1')
        self.parser.add_argument('--no_value21_enable_soft_harm_penalty',
                                 dest='value21_enable_soft_harm_penalty',
                                 action='store_false',
                                 help='disable soft harm risk penalty for v2.1')
        self.parser.add_argument('--flow_moe_rerank_gap_tau',
                                 type=float,
                                 default=0.05,
                                 help='top1-top2 base cost gap threshold for ambiguous tracks')
        self.parser.add_argument('--flow_moe_rerank_close_tau',
                                 type=float,
                                 default=0.03,
                                 help='cost window for near-tie candidate counting')
        self.parser.add_argument('--flow_moe_rerank_max_alpha',
                                 type=float,
                                 default=0.35,
                                 help='maximum expert cost fusion weight for ambiguous rerank')
        self.parser.add_argument('--flow_moe_rerank_min_conf',
                                 type=float,
                                 default=0.20,
                                 help='minimum expert confidence required for Flow-MoE rerank')
        self.parser.add_argument('--flow_router_mode', '--flow-router-mode',
                                 dest='flow_router_mode',
                                 type=str,
                                 default='score_top1',
                                 help='Flow-MoE router mode; v1 supports score_top1')
        self.parser.add_argument('--flow_moe_downscale',
                                 type=int,
                                 default=2,
                                 help='downscale factor for LK flow estimation')
        self.parser.add_argument('--flow_moe_lk_max_corners',
                                 type=int,
                                 default=1200,
                                 help='maximum LK feature corners')
        self.parser.add_argument('--flow_moe_lk_quality_level',
                                 type=float,
                                 default=0.01,
                                 help='LK goodFeaturesToTrack quality level')
        self.parser.add_argument('--flow_moe_lk_min_distance',
                                 type=float,
                                 default=3.0,
                                 help='LK goodFeaturesToTrack minimum distance')
        self.parser.add_argument('--flow_moe_orb_features',
                                 type=int,
                                 default=1200,
                                 help='ORB features for homography/affine diagnostics')
        self.parser.add_argument('--flow_moe_orb_fast_threshold',
                                 type=int,
                                 default=12,
                                 help='ORB FAST threshold')
        self.parser.add_argument('--flow_moe_min_points',
                                 type=int,
                                 default=20,
                                 help='minimum points for motion model fitting')
        self.parser.add_argument('--flow_moe_ransac_reproj',
                                 type=float,
                                 default=4.0,
                                 help='RANSAC reprojection threshold for 2D motion models')
        self.parser.add_argument('--flow_moe_min_global_score',
                                 type=float,
                                 default=0.025,
                                 help='minimum global expert score')
        self.parser.add_argument('--flow_moe_min_inlier_ratio',
                                 type=float,
                                 default=0.20,
                                 help='minimum global model inlier ratio')
        self.parser.add_argument('--flow_moe_min_coverage',
                                 type=float,
                                 default=0.22,
                                 help='minimum spatial coverage for global model')
        self.parser.add_argument('--flow_moe_max_residual_p90',
                                 type=float,
                                 default=10.0,
                                 help='maximum p90 residual for global model')
        self.parser.add_argument('--flow_moe_min_residual_mag',
                                 type=float,
                                 default=1.0,
                                 help='minimum local residual magnitude for residual expert')
        self.parser.add_argument('--flow_moe_max_residual_mag',
                                 type=float,
                                 default=35.0,
                                 help='maximum local residual magnitude for residual expert')
        self.parser.add_argument('--flow_moe_min_direction_consistency',
                                 type=float,
                                 default=0.30,
                                 help='minimum local flow direction consistency')
        self.parser.add_argument('--flow_moe_min_local_sanity',
                                 type=float,
                                 default=0.20,
                                 help='minimum local residual spatial sanity')
        self.parser.add_argument('--flow_moe_residual_radius',
                                 type=float,
                                 default=0.35,
                                 help='bbox-relative radius for local residual flow')
        self.parser.add_argument('--flow_moe_route_threshold',
                                 type=float,
                                 default=0.35,
                                 help='top-1 route threshold; below this uses KF')
        self.parser.add_argument('--flow_moe_min_top_gap',
                                 type=float,
                                 default=0.05,
                                 help='minimum top1-top2 score gap; below this uses KF')
        self.parser.add_argument('--flow_moe_residual_gain_threshold',
                                 type=float,
                                 default=0.12,
                                 help='minimum local residual correction gain over the best global expert')
        self.parser.add_argument('--flow_moe_aff_w_inlier',
                                 type=float,
                                 default=0.55,
                                 help='S_aff inlier weight')
        self.parser.add_argument('--flow_moe_aff_w_coverage',
                                 type=float,
                                 default=0.35,
                                 help='S_aff coverage weight')
        self.parser.add_argument('--flow_moe_aff_w_residual',
                                 type=float,
                                 default=0.25,
                                 help='S_aff residual penalty weight')
        self.parser.add_argument('--flow_moe_homo_w_inlier',
                                 type=float,
                                 default=0.50,
                                 help='S_homo inlier weight')
        self.parser.add_argument('--flow_moe_homo_w_coverage',
                                 type=float,
                                 default=0.40,
                                 help='S_homo coverage weight')
        self.parser.add_argument('--flow_moe_homo_w_residual',
                                 type=float,
                                 default=0.30,
                                 help='S_homo residual penalty weight')
        self.parser.add_argument('--flow_moe_res_w_mag',
                                 type=float,
                                 default=0.35,
                                 help='S_res local residual magnitude weight')
        self.parser.add_argument('--flow_moe_res_w_dir',
                                 type=float,
                                 default=0.45,
                                 help='S_res direction consistency weight')
        self.parser.add_argument('--flow_moe_res_w_dynamic',
                                 type=float,
                                 default=0.30,
                                 help='S_res dynamic penalty weight')
        self.parser.add_argument('--flow_moe_residual_norm_scale',
                                 type=float,
                                 default=12.0,
                                 help='normalizer for h/g residual p90')
        self.parser.add_argument('--flow_moe_local_residual_norm_scale',
                                 type=float,
                                 default=10.0,
                                 help='normalizer for local residual magnitude')

        # 测试阶段的输入数据模式: video or image dir
        self.parser.add_argument('--input-mode',
                                 type=str,
                                 default='video',  # video or image_dir or img_path_list_txt
                                 help='input data type(video or image dir)')

        # 输入的video文件路径
        self.parser.add_argument('--input-video',
                                 type=str,
                                 default='../videos/uav_339.mp4',
                                 help='path to the input video')

        # 输入的image目录
        self.parser.add_argument('--input-img',
                                 type=str,
                                 default='/users/duanyou/c5/all_pretrain/test.txt',  # ../images/
                                 help='path to the input image directory or image file list(.txt)')

        self.parser.add_argument('--output-format',
                                 type=str,
                                 default='video',
                                 help='video or text')
        self.parser.add_argument('--output-root',
                                 type=str,
                                 default='../results',
                                 help='expected output root path')

        # mot: 选择数据集的配置文件
        self.parser.add_argument('--data_cfg', type=str,
                                 default='../src/lib/cfg/visdrone.json',  # 'mcmot_det.json', 'visdrone.json'
                                 help='load data from cfg')
        # self.parser.add_argument('--data_cfg', type=str,
        #                          default='../src/lib/cfg/mcmot.json',  # mcmot.json, mcmot_det.json,
        #                          help='load data from cfg')
        self.parser.add_argument('--data_dir',
                                 type=str,
                                 default=os.path.join(project_root, 'data'))

        # loss
        self.parser.add_argument('--mse_loss',  # default: false
                                 action='store_true',
                                 help='use mse loss or focal loss to train '
                                      'keypoint heatmaps.')
        self.parser.add_argument('--reg_loss',
                                 default='l1',
                                 help='regression loss: sl1 | l1 | l2')  # sl1: smooth L1 loss
        self.parser.add_argument('--hm_weight',
                                 type=float,
                                 default=1,
                                 help='loss weight for keypoint heatmaps.')
        self.parser.add_argument('--off_weight',
                                 type=float,
                                 default=1,
                                 help='loss weight for keypoint local offsets.')

        self.parser.add_argument('--wh_weight',
                                 type=float,
                                 default=0.1,
                                 help='loss weight for bounding box size.')
        self.parser.add_argument('--id_loss',
                                 default='ce',
                                 help='reid loss: ce | triplet')
        self.parser.add_argument('--id_weight',
                                 type=float,
                                 default=1,  # 0 for detection only and 1 for detection and re-id
                                 help='loss weight for id')  # ReID feature extraction or not
        

        self.parser.add_argument('--reid_dim',
                                 type=int,
                                 default=128,  # 128, 256, 512
                                 help='feature dim for reid')
        self.parser.add_argument('--input-wh',
                                 type=tuple,
                                 default=(1088, 608),  # (768, 448) or (1088, 608)
                                 help='net input resplution')

        # ----------------------1~10 object classes are what we need
        # pedestrian      (1),  --> 0
        # people          (2),  --> 1
        # bicycle         (3),  --> 2
        # car             (4),  --> 3
        # van             (5),  --> 4
        # truck           (6),  --> 5
        # tricycle        (7),  --> 6
        # awning-tricycle (8),  --> 7
        # bus             (9),  --> 8
        # motor           (10), --> 9
        # ----------------------

        # others          (11)
        self.parser.add_argument('--reid_cls_ids',
                                 default='0,1,2,3,4,5,6,7,8,9',  # '0,1,2,3,4' or '0,1,2,3,4,5,6,7,8,9'
                                 help='')  # the object classes need to do reid

        self.parser.add_argument('--norm_wh', action='store_true',
                                 help='L1(\hat(y) / y, 1) or L1(\hat(y), y)')
        self.parser.add_argument('--dense_wh', action='store_true',
                                 help='apply weighted regression near center or '
                                      'just apply regression on center point.')
        self.parser.add_argument('--cat_spec_wh',
                                 action='store_true',
                                 help='category specific bounding box size.')
        self.parser.add_argument('--not_reg_offset',
                                 action='store_true',
                                 help='not regress local offset.')

        self.parser.add_argument("--local-rank",
                                 type=int,
                                 default=1,
                                 help="number of cpu threads to use during batch generation")

        self.parser.add_argument('--save_dir_result',
                                 default='Lun_6_test_track_try',
                                 type=str)

        self.parser.add_argument('--tri',
                                 action='store_true')



    def parse(self, args=''):
        if args == '':
            opt = self.parser.parse_args()
        else:
            opt = self.parser.parse_args(args)

        opt.gpus_str = opt.gpus
        opt.gpus = [int(gpu) for gpu in opt.gpus.split(',')]
        # opt.gpus = [i for i in range(len(opt.gpus))] if opt.gpus[0] >= 0 else [-1]
        # print("opt.gpus", opt.gpus)
        opt.lr_step = [int(i) for i in opt.lr_step.split(',')]

        opt.fix_res = not opt.keep_res
        print('Fix size testing.' if opt.fix_res else 'Keep resolution testing.')

        opt.reg_offset = not opt.not_reg_offset

        if opt.head_conv == -1:  # init default head_conv
            opt.head_conv = 256 if 'dla' in opt.arch else 256
        opt.pad = 31
        opt.num_stacks = 1

        if opt.trainval:
            opt.val_intervals = 100000000

        if opt.master_batch_size == -1:
            opt.master_batch_size = opt.batch_size // len(opt.gpus)
        rest_batch_size = (opt.batch_size - opt.master_batch_size)
        opt.chunk_sizes = [opt.master_batch_size]
        for i in range(len(opt.gpus) - 1):
            slave_chunk_size = rest_batch_size // (len(opt.gpus) - 1)
            if i < rest_batch_size % (len(opt.gpus) - 1):
                slave_chunk_size += 1
            opt.chunk_sizes.append(slave_chunk_size)
        print('training chunk_sizes:', opt.chunk_sizes)

        opt.root_dir = os.path.join(os.path.dirname(__file__), '..', '..')
        opt.exp_dir = os.path.join(opt.root_dir, 'exp', opt.task)
        opt.save_dir = os.path.join(opt.exp_dir, opt.exp_id)
        opt.debug_dir = os.path.join(opt.save_dir, 'debug')
        print('The output will be saved to ', opt.save_dir)

        if opt.resume and opt.load_model == '':
            model_path = opt.save_dir[:-4] if opt.save_dir.endswith('TEST') \
                else opt.save_dir
            opt.load_model = os.path.join(model_path, 'model_last.pth')
        return opt

    def update_dataset_info_and_set_heads(self, opt, dataset):
        """
        :param opt:
        :param dataset:
        :return:
        """
        input_h, input_w = dataset.default_input_wh  # 图片的高和宽
        opt.mean, opt.std = dataset.mean, dataset.std  # 均值 方差
        opt.num_classes = dataset.num_classes  # 类别数
        print('num_classes:', opt.num_classes)
        for reid_id in opt.reid_cls_ids.split(','):
            if int(reid_id) > opt.num_classes - 1:
                print('[Err]: configuration conflict of reid_cls_ids and num_classes!')
                return

        # input_h(w): opt.input_h overrides opt.input_res overrides dataset default
        input_h = opt.input_res if opt.input_res > 0 else input_h
        input_w = opt.input_res if opt.input_res > 0 else input_w
        opt.input_h = opt.input_h if opt.input_h > 0 else input_h
        opt.input_w = opt.input_w if opt.input_w > 0 else input_w
        opt.output_h = opt.input_h // opt.down_ratio  # 输出特征图的宽高
        opt.output_w = opt.input_w // opt.down_ratio
        opt.input_res = max(opt.input_h, opt.input_w)
        opt.output_res = max(opt.output_h, opt.output_w)

        if opt.task == 'mot':
            opt.heads = {'hm': opt.num_classes,
                         'wh': 2 if not opt.cat_spec_wh else 2 * opt.num_classes,
                         'id': opt.reid_dim
                             }
            # opt.heads = {'hm': opt.num_classes,
            #              'wh': 2 if not opt.cat_spec_wh else 2 * opt.num_classes,
            #              'id': opt.reid_dim
            #                  }


            if opt.reg_offset:
                opt.heads.update({'reg': 2})

            # opt.nID = dataset.nID

            # 用nID_dict取代nID
            if opt.id_weight > 0:
                opt.nID_dict = dataset.nID_dict

        else:
            assert 0, 'task not defined!'

        print('heads: ', opt.heads)
        return opt

    def init(self, args=''):
        opt = self.parse(args)

        default_dataset_info = {
            'mot': {'default_input_wh': [opt.input_wh[1], opt.input_wh[0]],  # [608, 1088], [320, 640]
                    'num_classes': len(opt.reid_cls_ids.split(',')),  # 1
                    'mean': [0.408, 0.447, 0.470],
                    'std': [0.289, 0.274, 0.278],
                    'dataset': 'jde',
                    'nID': 14455,
                    'nID_dict': {}},
        }

        class Struct:
            def __init__(self, entries):
                for k, v in entries.items():
                    self.__setattr__(k, v)

        h_w = default_dataset_info[opt.task]['default_input_wh']
        opt.img_size = (h_w[1], h_w[0])
        print('Net input image size: {:d}×{:d}'.format(h_w[1], h_w[0]))

        dataset = Struct(default_dataset_info[opt.task])
        opt.dataset = dataset.dataset
        opt = self.update_dataset_info_and_set_heads(opt, dataset)

        return opt
