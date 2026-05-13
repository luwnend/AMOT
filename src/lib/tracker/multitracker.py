from collections import deque
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict

from lib.models import *
from lib.models.decode import mot_decode
from lib.models.model import create_model, load_model
from lib.models.utils import _tranpose_and_gather_feat
from lib.tracker import matching as matching
from lib.tracking_utils.kalman_filter import KalmanFilter
from lib.tracking_utils.geo_cache import GeoCacheReader
from lib.tracking_utils.log import logger
from lib.tracking_utils.utils import *
from lib.utils.post_process import ctdet_post_process
from .basetrack import BaseTrack, MCBaseTrack, TrackState

from lib.tracking_utils.gmc import GMC
from lib.tracking_utils.flow_motion_experts import FlowMotionExperts
from lib.tracking_utils.flow_router import FlowRouter
from lib.tracking_utils.conflict_moe_router import ConflictMoERouter
from lib.tracking_utils.conflict_moe_experts import ConflictMoEExperts
from lib.tracking_utils.conflict_cost_refiner import ConflictMoECostRefiner
from lib.tracking_utils.conflict_reassignment import ConflictAssociationRefiner
from lib.tracking_utils.motion_source_moe import MotionSourceMoE
from lib.tracking_utils.stage_aware_conflict_moe import StageAwareConflictMoERefiner
from lib.tracker.geometry_motion import GeometryMotionPrior

from gen_dataset_visdrone import cls2id, id2cls  # visdrone
# from gen_labels_detrac_mcmot import cls2id, id2cls  # mcmot_c5

# exp2 在exp1的基础上，保留轨迹的最新观测，但是感觉没写对，故建立exp3进行进一步修改
# TODO: Multi-class Track class
class MCTrack(MCBaseTrack):
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, temp_feat, num_classes, cls_id, buff_size=30):
        """
        :param tlwh:
        :param score:
        :param temp_feat:
        :param num_classes:
        :param cls_id:
        :param buff_size:
        """
        # object class id
        self.cls_id = cls_id

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=float)

        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.track_len = 0

        self.smooth_feat = None
        self.update_features(temp_feat)
        self.features = deque([], maxlen=buff_size)  # 指定了限制长度
        self.alpha = 0.9

        self.curr_tlwh = np.asarray(tlwh, dtype=float)

        self.tlwh_deque = deque([], maxlen=30)
        self.geo_tlwh = None
        self.geo_conf = 0.0
        self.geo_valid = False
        self.prior_tlwh = None
        self.prior_source = "kf"

    def update_features(self, feat, alpha=None):
        # L2 normalizing
        feat /= np.linalg.norm(feat)
        if alpha is not  None:
            self.alpha= 1-alpha
        else:
            self.alpha = 0.9

        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1.0 - self.alpha) * feat

        self.features.append(feat)

        # L2 normalizing
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(tracks):
        if len(tracks) > 0:
            multi_mean = np.asarray([track.mean.copy() for track in tracks])
            multi_covariance = np.asarray([track.covariance for track in tracks])

            for i, st in enumerate(tracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0

            multi_mean, multi_covariance = MCTrack.shared_kalman.multi_predict(multi_mean, multi_covariance)

            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                tracks[i].mean = mean
                tracks[i].covariance = cov


    def multi_gmc(stracks, H=np.eye(2, 3)):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            R = H[:2, :2]

            # keep larger scale factor only // 23.05.03 inpyosong
            larger_scale = max(R[0, 0], R[1, 1])
            uniform_scale_matrix = np.array([[larger_scale, 0], [0, larger_scale]])
            R = uniform_scale_matrix

            R8x8 = np.kron(np.eye(4, dtype=float), R)
            t = H[:2, 2]

            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                mean = R8x8.dot(mean)
                mean[:2] += t
                cov = R8x8.dot(cov).dot(R8x8.transpose())

                stracks[i].mean = mean
                stracks[i].covariance = cov

    def reset_track_id(self):
        self.reset_track_count(self.cls_id)

    def activate(self, kalman_filter, frame_id):
        """Start a new track"""
        self.kalman_filter = kalman_filter  # assign a filter to each track?

        # update track id for the object class
        self.track_id = self.next_id(self.cls_id)

        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.curr_tlwh = self._tlwh
        self.track_len = 0
        self.state = TrackState.Tracked  # set flag 'tracked'

        self.tlwh_deque.append((frame_id, self._tlwh))

        # self.is_activated = True
        if frame_id == 1:  # to record the first frame's detection result
            self.is_activated = True

        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        # kalman update
        self.mean, self.covariance = self.kalman_filter.update(self.mean,
                                                               self.covariance,
                                                               self.tlwh_to_xyah(new_track.tlwh))

        # feature vector update
        self.update_features(new_track.curr_feat)

        self.curr_tlwh = new_track.curr_tlwh
        self.tlwh_deque.append((frame_id, new_track.curr_tlwh))

        self.track_len = 0
        self.frame_id = frame_id

        self.state = TrackState.Tracked  # set flag 'tracked'
        self.is_activated = True

        if new_id:  # update track id for the object class
            self.track_id = self.next_id(self.cls_id)

    def update_retrack(self, curr_tlwh, frame_id):
        """
        Update a matched track
        :type new_track: Track
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.track_len += 1

        self.state = TrackState.Tracked  # set flag 'tracked'

        self.curr_tlwh = curr_tlwh

        self.frame_id = frame_id

        # self.mean, self.covariance = self.kalman_filter.update(
        #     self.mean, self.covariance, self.tlwh_to_xyah(curr_tlwh)
        # )

    def update(self, new_track, frame_id, alpha=None,update_feature=True):
        """
        Update a matched track
        :type new_track: Track
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.track_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(self.mean,
                                                               self.covariance,
                                                               self.tlwh_to_xyah(new_tlwh))
        self.state = TrackState.Tracked  # set flag 'tracked'
        self.is_activated = True  # set flag 'activated'

        self.score = new_track.score

        self.curr_tlwh = new_tlwh
        self.tlwh_deque.append((frame_id, new_track.curr_tlwh))

        if update_feature:
            self.update_features(new_track.curr_feat, alpha)

    @property
    # @jit(nopython=True)
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()

        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    # @jit(nopython=True)
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    # @jit(nopython=True)
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()  # numpy中的.copy()是深拷贝
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def tlwh_to_center(tlwh):
        x, y, w, h = tlwh
        return np.array([x + w / 2.0, y + h / 2.0]), np.array([w, h])

    def __repr__(self):
        return 'OT_({}-{})_({}-{})'.format(self.cls_id, self.track_id, self.start_frame, self.end_frame)



# rewrite a post processing(without using affine matrix)
def map2orig(dets, h_out, w_out, h_orig, w_orig, num_classes):
    """
    :param dets:
    :param h_out:
    :param w_out:
    :param h_orig:
    :param w_orig:
    :param num_classes:
    :return: dict of detections(key: cls_id)
    """

    def get_padding():
        """
        :return: pad_1, pad_2, pad_type('pad_x' or 'pad_y'), new_shape(w, h)
        """
        ratio_x = float(w_out) / w_orig
        ratio_y = float(h_out) / h_orig
        ratio = min(ratio_x, ratio_y)
        new_shape = (round(w_orig * ratio), round(h_orig * ratio))  # new_w, new_h

        pad_x = (w_out - new_shape[0]) * 0.5  # width padding
        pad_y = (h_out - new_shape[1]) * 0.5  # height padding
        top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
        left, right = round(pad_x - 0.1), round(pad_x + 0.1)
        if ratio == ratio_x:  # pad_y
            return top, bottom, 'pad_y', new_shape
        else:  # pad_x
            return left, right, 'pad_x', new_shape

    pad_1, pad_2, pad_type, new_shape = get_padding()

    dets = dets.detach().cpu().numpy()
    dets = dets.reshape(1, -1, dets.shape[2])  # default: 1×128×6
    dets = dets[0]  # 128×6

    dets_dict = {}

    if pad_type == 'pad_x':
        dets[:, 0] = (dets[:, 0] - pad_1) / new_shape[0] * w_orig  # x1
        dets[:, 2] = (dets[:, 2] - pad_1) / new_shape[0] * w_orig  # x2
        dets[:, 1] = dets[:, 1] / h_out * h_orig  # y1
        dets[:, 3] = dets[:, 3] / h_out * h_orig  # y2
    else:  # 'pad_y'
        dets[:, 0] = dets[:, 0] / w_out * w_orig  # x1
        dets[:, 2] = dets[:, 2] / w_out * w_orig  # x2
        dets[:, 1] = (dets[:, 1] - pad_1) / new_shape[1] * h_orig  # y1
        dets[:, 3] = (dets[:, 3] - pad_1) / new_shape[1] * h_orig  # y2

    classes = dets[:, -1]
    for cls_id in range(num_classes):
        inds = (classes == cls_id)
        dets_dict[cls_id] = dets[inds, :]

    return dets_dict


class MCJDETracker(object):
    def __init__(self, opt, frame_rate=30, seq_name=None):
        self.opt = opt
        self.seq_name = seq_name

        # ----- init model
        print('Creating model...')
        self.model = create_model(opt.arch, opt.heads, opt.head_conv)
        self.model = load_model(self.model, opt.load_model)  # load specified checkpoint
        self.model = self.model.to(opt.device)
        self.model.eval()

        # ----- track_lets
        self.tracked_tracks_dict = defaultdict(list)  # value type: list[STrack]
        self.lost_tracks_dict = defaultdict(list)  # value type: list[STrack]
        self.removed_tracks_dict = defaultdict(list)  # value type: list[STrack]

        self.frame_id = 0
        self.det_thresh = opt.conf_thres
        self.buffer_size = int(frame_rate / 30.0 * opt.track_buffer)  # int(frame_rate / 30.0 * opt.track_buffer)
        self.max_time_lost = self.buffer_size
        self.max_per_image = self.opt.K  # max objects per image
        self.mean = np.array(opt.mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(opt.std, dtype=np.float32).reshape(1, 1, 3)

        # ----- using kalman filter to stabilize tracking
        self.kalman_filter = KalmanFilter()

        self.past_id_feature = deque([], maxlen=2)
        self.past_reg = deque([], maxlen=2)

        self.gmc = None
        if getattr(opt, 'use_gmc', False):
            self.gmc = GMC(
                method=getattr(opt, 'gmc_method', 'sparseOptFlow'),
                downscale=getattr(opt, 'gmc_downscale', 2),
                verbose=[seq_name, False],
            )
        self.flow_moe = None
        self.flow_router = None
        self.conflict_moe_router = None
        self.conflict_moe_experts = None
        self.conflict_cost_refiner = None
        self.conflict_refiner = None
        self.motion_source_moe = None
        self.stage_aware_conflict_moe = None
        self.prev_img_0 = None
        self.flow_moe_debug_file = getattr(opt, 'flow_moe_debug_file', '')
        self.flow_moe_debug_header_written = False
        if (getattr(opt, 'use_flow_moe', False) or getattr(opt, 'use_flow_moe_rerank', False)
                or getattr(opt, 'use_conflict_moe', False)
                or getattr(opt, 'use_conflict_cost_refiner', False)
                or getattr(opt, 'use_conflict_refiner', False)
                or getattr(opt, 'use_stage_aware_conflict_moe', False)):
            self.flow_moe = FlowMotionExperts(opt)
            self.flow_router = FlowRouter(opt)
        if getattr(opt, 'use_conflict_moe', False) or getattr(opt, 'use_conflict_refiner', False):
            self.conflict_moe_router = ConflictMoERouter(opt)
            self.conflict_moe_experts = ConflictMoEExperts(opt)
        if getattr(opt, 'use_conflict_cost_refiner', False):
            self.conflict_cost_refiner = ConflictMoECostRefiner(opt)
        if getattr(opt, 'use_conflict_refiner', False):
            self.conflict_refiner = ConflictAssociationRefiner(opt, linear_assignment=matching.linear_assignment)
        if getattr(opt, 'use_motion_source_moe', False):
            self.motion_source_moe = MotionSourceMoE(opt)
        if getattr(opt, 'use_stage_aware_conflict_moe', False):
            self.stage_aware_conflict_moe = StageAwareConflictMoERefiner(opt)
        self.geo_prior = None
        if getattr(opt, 'use_geo_prior', False):
            intrinsics_file = getattr(opt, 'geo_intrinsics_file', '') or None
            cache_reader = GeoCacheReader(
                getattr(opt, 'geo_cache_dir', ''),
                intrinsics_file=intrinsics_file,
                allow_approx_intrinsics=getattr(opt, 'geo_allow_approx_intrinsics', False),
                use_pose_metadata_quality=getattr(opt, 'geo_use_pose_metadata_quality', False),
                pose_min_inliers=getattr(opt, 'geo_pose_min_inliers', 0.0),
                pose_min_inlier_ratio=getattr(opt, 'geo_pose_min_inlier_ratio', 0.0),
                pose_quality_inliers=getattr(opt, 'geo_pose_quality_inliers', 80.0),
                pose_quality_inlier_ratio=getattr(opt, 'geo_pose_quality_inlier_ratio', 0.03),
            )
            self.geo_prior = GeometryMotionPrior(opt, cache_reader)

    def reset(self):
        """
        :return:
        """
        # Reset tracks dict
        self.tracked_tracks_dict = defaultdict(list)  # value type: list[Track]
        self.lost_tracks_dict = defaultdict(list)  # value type: list[Track]
        self.removed_tracks_dict = defaultdict(list)  # value type: list[Track]

        # Reset frame id
        self.frame_id = 0

        # Reset kalman filter to stabilize tracking
        self.kalman_filter = KalmanFilter()
        self.prev_img_0 = None
        self.flow_moe_debug_header_written = False

    def post_process(self, dets, meta):
        """
        2D bbox检测结果后处理
        :param dets:
        :param meta:
        :return:
        """
        dets = dets.detach().cpu().numpy()
        dets = dets.reshape(1, -1, dets.shape[2])  # default: 1×128×6

        # affine transform
        dets = ctdet_post_process(dets.copy(),
                                  [meta['c']], [meta['s']],
                                  meta['out_height'],
                                  meta['out_width'],
                                  self.opt.num_classes)

        dets = dets[0]  # fetch the first image dets results(batch_size = 1 by default)

        return dets

    def merge_outputs(self, detections):
        """
        :param detections:
        :return:
        """
        results = {}
        for j in range(1, self.opt.num_classes + 1):
            results[j] = np.concatenate([detection[j] for detection in detections],
                                        axis=0).astype(np.float32)

        scores = np.hstack([results[j][:, 4] for j in range(1, self.opt.num_classes + 1)])
        if len(scores) > self.max_per_image:
            kth = len(scores) - self.max_per_image
            thresh = np.partition(scores, kth)[kth]
            for j in range(1, self.opt.num_classes + 1):
                keep_inds = (results[j][:, 4] >= thresh)
                results[j] = results[j][keep_inds]

        return results

    def update_tracking(self,im_blob, img_0, img_path=None):
        """
        :param im_blob:
        :param img_0:
        :return:
        """
        # update frame id
        self.frame_id += 1

        # ----- reset the track ids for all object classes in the first frame
        if self.frame_id == 1:
            MCTrack.init_count(self.opt.num_classes)

        # record tracking results, key: class_id
        activated_tracks_dict = defaultdict(list)
        refined_tracks_dict = defaultdict(list)
        lost_tracks_dict = defaultdict(list)
        removed_tracks_dict = defaultdict(list)
        output_tracks_dict = defaultdict(list)

        height, width = img_0.shape[0], img_0.shape[1]  # H, W of original input image
        net_height, net_width = im_blob.shape[2], im_blob.shape[3]  # H, W of net input

        c = np.array([width * 0.5, height * 0.5], dtype=np.float32)
        s = max(float(net_width) / float(net_height) * height, width) * 1.0
        h_out = net_height // self.opt.down_ratio
        w_out = net_width // self.opt.down_ratio

        ''' Step 1: Network forward, get detections & embeddings'''
        with torch.no_grad():
            output = self.model.forward(im_blob)[-1]
            hm = output['hm'].sigmoid_()
            wh = output['wh']
            reg = output['reg'] if self.opt.reg_offset else None
            id_feature = output['id']

            # L2 normalize the reid feature vector
            id_feature = F.normalize(id_feature, dim=1)

            self.past_id_feature.append(id_feature)
            self.past_reg.append(reg)

            #  detection decoding
            dets, inds, cls_inds_mask = mot_decode(heatmap=hm,
                                                   wh=wh,
                                                   reg=reg,
                                                   num_classes=self.opt.num_classes,
                                                   cat_spec_wh=self.opt.cat_spec_wh,
                                                   K=self.opt.K)

            # ----- get ReID feature vector by object class
            cls_id_feats = []  # topK feature vectors of each object class
            for cls_id in range(self.opt.num_classes):  # cls_id starts from 0
                # get inds of each object class
                cls_inds = inds[:, cls_inds_mask[cls_id]]

                # gather feats for each object class
                cls_id_feature = _tranpose_and_gather_feat(id_feature, cls_inds)  # inds: 1×128
                cls_id_feature = cls_id_feature.squeeze(0)  # n × FeatDim
                cls_id_feature = cls_id_feature.cpu().numpy()
                cls_id_feats.append(cls_id_feature)

        # translate and scale
        dets = map2orig(dets, h_out, w_out, height, width, self.opt.num_classes)

        gmc_warp = None
        if self.gmc is not None:
            gmc_dets = []
            for gmc_cls_id in range(self.opt.num_classes):
                cls_for_gmc = dets[gmc_cls_id]
                if len(cls_for_gmc) > 0:
                    gmc_dets.append(cls_for_gmc[:, :4])
            gmc_dets = np.concatenate(gmc_dets, axis=0) if len(gmc_dets) > 0 else None
            gmc_warp = self.gmc.apply(img_0, gmc_dets)
            if isinstance(gmc_warp, tuple):
                gmc_warp = gmc_warp[0]
            if gmc_warp is None:
                gmc_warp = np.eye(2, 3)
            if getattr(self.opt, 'gmc_debug', False):
                logger.info('GMC frame {} method={} H={}'.format(
                    self.frame_id,
                    getattr(self.opt, 'gmc_method', 'sparseOptFlow'),
                    np.array2string(gmc_warp, precision=4)))

        # ----- parse each object class
        for cls_id in range(self.opt.num_classes):
            cls_dets = dets[cls_id]

            # filter out low confidence detections
            remain_inds = cls_dets[:, 4] > self.opt.conf_thres

            if cls_id == 4:
                inds_low = cls_dets[:, 4] > 1
            elif cls_id == 5 or cls_id==8:
                inds_low = cls_dets[:, 4] > 0.1
            else:
                inds_low = cls_dets[:, 4] > 0.2

            inds_high = cls_dets[:, 4] < self.opt.conf_thres
            inds_second = np.logical_and(inds_low, inds_high)
            cls_dets_second = cls_dets[inds_second]
            cls_id_feature_second = cls_id_feats[cls_id][inds_second]

            cls_dets = cls_dets[remain_inds]
            cls_id_feature = cls_id_feats[cls_id][remain_inds]

            if len(cls_dets) > 0:
                '''Detections, tlbrs: top left bottom right score'''
                cls_detects = []
                for det_index, (tlbrs, feat) in enumerate(zip(cls_dets[:, :5], cls_id_feature)):
                    det_track = MCTrack(MCTrack.tlbr_to_tlwh(tlbrs[:4]), tlbrs[4], feat,
                                        self.opt.num_classes, cls_id, 30)
                    det_track.det_index = det_index
                    cls_detects.append(det_track)
            else:
                cls_detects = []

            if len(cls_dets_second) > 0:
                cls_detects_second = []
                for det_index, (tlbrs, feat) in enumerate(zip(cls_dets_second[:, :5], cls_id_feature_second)):
                    det_track = MCTrack(MCTrack.tlbr_to_tlwh(tlbrs[:4]), tlbrs[4], feat,
                                        self.opt.num_classes, cls_id, 30)
                    det_track.det_index = det_index
                    cls_detects_second.append(det_track)
            else:
                cls_detects_second = []


            ''' Add newly detected tracks to tracked_tracks'''
            unconfirmed_dict = defaultdict(list)
            tracked_tracks_dict = defaultdict(list)
            for track in self.tracked_tracks_dict[cls_id]:
                if not track.is_activated:
                    unconfirmed_dict[cls_id].append(track)
                else:
                    tracked_tracks_dict[cls_id].append(track)

            # building tracking pool for the current frame
            # Predict the current location with KF
            MCTrack.multi_predict(self.lost_tracks_dict[cls_id])
            MCTrack.multi_predict(tracked_tracks_dict[cls_id])
            if gmc_warp is not None:
                MCTrack.multi_gmc(self.lost_tracks_dict[cls_id], gmc_warp)
                MCTrack.multi_gmc(tracked_tracks_dict[cls_id], gmc_warp)
                MCTrack.multi_gmc(unconfirmed_dict[cls_id], gmc_warp)

            track_pool_dict = defaultdict(list)
            track_pool_dict[cls_id] = join_tracks(tracked_tracks_dict[cls_id], self.lost_tracks_dict[cls_id])

            if self.geo_prior is not None and self.frame_id > 1:
                self.geo_prior.apply(
                    track_pool_dict[cls_id],
                    self.seq_name,
                    self.frame_id - 1,
                    self.frame_id,
                    img_0.shape,
                )
                if getattr(self.opt, 'geo_debug', False) and len(track_pool_dict[cls_id]) > 0:
                    valid_count = sum(1 for track in track_pool_dict[cls_id] if getattr(track, 'geo_valid', False))
                    fallback_count = len(track_pool_dict[cls_id]) - valid_count
                    confs = [getattr(track, 'geo_conf', 0.0)
                             for track in track_pool_dict[cls_id] if getattr(track, 'geo_valid', False)]
                    avg_conf = float(np.mean(confs)) if len(confs) > 0 else 0.0
                    logger.info('Geo prior frame {} cls {}: {}/{} valid'.format(
                        self.frame_id, cls_id, valid_count, len(track_pool_dict[cls_id])))
                    logger.info('Geo prior detail frame {} cls {}: avg_conf={:.3f}, fallback_to_kf={}'.format(
                        self.frame_id, cls_id, avg_conf, fallback_count))
            if (self.flow_moe is not None and not getattr(self.opt, 'use_flow_moe_rerank', False)
                    and not getattr(self.opt, 'use_conflict_moe', False)
                    and not getattr(self.opt, 'use_conflict_cost_refiner', False)
                    and not getattr(self.opt, 'use_conflict_refiner', False)
                    and not getattr(self.opt, 'use_stage_aware_conflict_moe', False)
                    and not getattr(self.opt, 'use_motion_source_moe', False)
                    and self.prev_img_0 is not None and self.frame_id > 1):
                packet, usage = self.flow_moe.apply(
                    track_pool_dict[cls_id],
                    self.prev_img_0,
                    img_0,
                    self.flow_router,
                    detections=cls_dets[:, :4] if len(cls_dets) > 0 else None,
                )
                if getattr(self.opt, 'flow_moe_debug', False) and len(track_pool_dict[cls_id]) > 0:
                    valid_count = sum(1 for track in track_pool_dict[cls_id]
                                      if getattr(track, 'flow_moe_valid', False))
                    experts = [getattr(track, 'flow_moe_expert', 'kf') for track in track_pool_dict[cls_id]]
                    logger.info('Flow-MoE frame {} cls {}: expert={}, valid={}/{}, reason={}'.format(
                        self.frame_id,
                        cls_id,
                        'usage {}'.format(usage),
                        valid_count,
                        len(track_pool_dict[cls_id]),
                        'per-track top1'))
                self._write_flow_moe_debug_row(
                    cls_id, 'track_pool', track_pool_dict[cls_id], packet, usage)

            ''' Step 2: First association, with embedding'''
            dist_off = matching.reid_motion(track_pool_dict[cls_id], cls_detects, self.past_id_feature,
                                            self.past_reg, h_out, w_out, height, width)
            dists = matching.embedding_distance(track_pool_dict[cls_id], cls_detects)
            base_iou_cost = matching.iou_distance(track_pool_dict[cls_id], cls_detects)
            prior_iou_cost = matching.prior_iou_distance(track_pool_dict[cls_id], cls_detects)
            use_conflict_cost_only = (
                getattr(self.opt, 'use_conflict_moe', False)
                and not getattr(self.opt, 'use_conflict_cost_refiner', False)
                and not getattr(self.opt, 'use_conflict_refiner', False)
                and not getattr(self.opt, 'use_motion_source_moe', False)
            )
            use_conflict_cost_refiner = (
                getattr(self.opt, 'use_conflict_cost_refiner', False)
                and self.conflict_cost_refiner is not None
                and not getattr(self.opt, 'use_motion_source_moe', False)
                and not getattr(self.opt, 'use_stage_aware_conflict_moe', False)
            )
            use_stage_aware_conflict = (
                getattr(self.opt, 'use_stage_aware_conflict_moe', False)
                and self.stage_aware_conflict_moe is not None
                and not getattr(self.opt, 'use_motion_source_moe', False)
            )
            use_motion_source_moe = (
                getattr(self.opt, 'use_motion_source_moe', False)
                and self.motion_source_moe is not None
            )
            motion_already_fused = False
            if use_motion_source_moe:
                C_IOU = prior_iou_cost if self.geo_prior is not None else base_iou_cost
                C_MoE, dist_iou, _ = self.motion_source_moe.build_motion_cost(
                    tracks=track_pool_dict[cls_id],
                    detections=cls_detects,
                    C_IOU=C_IOU,
                    C_AMC=dist_off,
                    C_App=dists,
                    prev_img=self.prev_img_0,
                    curr_img=img_0,
                    frame_id=self.frame_id,
                    seq_name=self.seq_name or '',
                    cls_id=cls_id,
                    stage='first',
                )
                motion_cost = C_MoE * dist_off
                motion_already_fused = True
            elif use_stage_aware_conflict:
                base_motion_cost = prior_iou_cost * dist_off if self.geo_prior is not None else base_iou_cost * dist_off
                expert_motion_cost = None
                if getattr(self.opt, 'stage_aware_expert_mode', 'full') != 'safe_only':
                    expert_motion_cost = self._conflict_refiner_expert_cost(
                        cls_id, 'first', track_pool_dict[cls_id], cls_detects, prior_iou_cost,
                        dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
                dist_iou, _ = self.stage_aware_conflict_moe.refine(
                    tracks=track_pool_dict[cls_id],
                    detections=cls_detects,
                    C_base=base_motion_cost,
                    C_expert=expert_motion_cost,
                    seq_name=self.seq_name or '',
                    frame_id=self.frame_id,
                    cls_id=cls_id,
                    stage='first',
                )
            elif use_conflict_cost_only:
                dist_iou = self._conflict_moe_assignment_cost(
                    cls_id, 'first', track_pool_dict[cls_id], cls_detects, prior_iou_cost,
                    dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif use_conflict_cost_refiner:
                base_motion_cost = prior_iou_cost * dist_off if self.geo_prior is not None else base_iou_cost * dist_off
                expert_motion_cost = None
                if getattr(self.opt, 'conflict_cost_expert_mode', 'full') != 'safe_only':
                    expert_motion_cost = self._conflict_refiner_expert_cost(
                        cls_id, 'first', track_pool_dict[cls_id], cls_detects, prior_iou_cost,
                        dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
                dist_iou, _ = self.conflict_cost_refiner.refine(
                    tracks=track_pool_dict[cls_id],
                    detections=cls_detects,
                    C_base=base_motion_cost,
                    C_expert=expert_motion_cost,
                    seq_name=self.seq_name or '',
                    frame_id=self.frame_id,
                    cls_id=cls_id,
                    stage='first',
                )
            elif getattr(self.opt, 'use_flow_moe_rerank', False):
                dist_iou = self._flow_moe_rerank_cost(
                    cls_id, 'first', track_pool_dict[cls_id], cls_detects, prior_iou_cost,
                    dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif self.geo_prior is not None or self.flow_moe is not None:
                dist_iou = prior_iou_cost * dist_off
                if getattr(self.opt, 'geo_debug', False):
                    valid_count = sum(1 for track in track_pool_dict[cls_id] if getattr(track, 'geo_valid', False))
                    logger.info('Geo prior_iou frame {} cls {}: tracks={}, dets={}, geo_valid={}, source={}'.format(
                        self.frame_id,
                        cls_id,
                        len(track_pool_dict[cls_id]),
                        len(cls_detects),
                        valid_count,
                        'mixed' if 0 < valid_count < len(track_pool_dict[cls_id]) else
                        ('geo' if valid_count == len(track_pool_dict[cls_id]) and valid_count > 0 else 'kf')))
            else:
                dist_iou = base_iou_cost * dist_off
            if not motion_already_fused:
                motion_cost = dist_iou.copy()
                dist_iou = matching.fuse_score_three(dist_iou, dists, cls_detects)

            matches, u_track, u_detection = matching.linear_assignment(dist_iou, thresh=0.6)
            if (getattr(self.opt, 'use_conflict_refiner', False) and self.conflict_refiner is not None
                    and not use_conflict_cost_refiner):
                expert_motion_cost = None
                if getattr(self.opt, 'conflict_refiner_safe_mode', 'strict') != 'all_safe':
                    expert_motion_cost = self._conflict_refiner_expert_cost(
                        cls_id, 'first', track_pool_dict[cls_id], cls_detects, prior_iou_cost,
                        dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
                matches, u_track, u_detection, _ = self.conflict_refiner.refine(
                    track_pool_dict[cls_id],
                    cls_detects,
                    dist_iou,
                    matches,
                    u_track,
                    u_detection,
                    delta_base_cost=motion_cost,
                    delta_expert_cost=expert_motion_cost,
                    match_thresh=0.6,
                    seq=self.seq_name or '',
                    frame=self.frame_id,
                    stage='first',
                    cls_id=cls_id,
                )
            self._write_association_debug_rows(
                cls_id, 'first', track_pool_dict[cls_id], cls_detects, base_iou_cost,
                prior_iou_cost, motion_cost, dist_iou, matches, u_track, u_detection)

            for i_tracked, i_det in matches:
                track = track_pool_dict[cls_id][i_tracked]
                det = cls_detects[i_det]
                if track.state == TrackState.Tracked:
                    track.update(cls_detects[i_det], self.frame_id)
                    activated_tracks_dict[cls_id].append(track)  # for multi-class
                else:
                    track.re_activate(det, self.frame_id, new_id=False)
                    refined_tracks_dict[cls_id].append(track)

            ''' Step 3: Second association, with IOU'''
            cls_detects = [cls_detects[i] for i in u_detection]
            r_tracked_tracks = [track_pool_dict[cls_id][i]
                                 for i in u_track if track_pool_dict[cls_id][i].state]
            base_iou_cost = matching.iou_distance(r_tracked_tracks, cls_detects)
            prior_iou_cost = matching.prior_iou_distance(r_tracked_tracks, cls_detects)
            if use_conflict_cost_only:
                dist_iou = self._conflict_moe_assignment_cost(
                    cls_id, 'second', r_tracked_tracks, cls_detects, prior_iou_cost,
                    None, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif use_stage_aware_conflict:
                base_motion_cost = prior_iou_cost if self.geo_prior is not None else base_iou_cost
                expert_motion_cost = None
                if getattr(self.opt, 'stage_aware_expert_mode', 'full') != 'safe_only':
                    expert_motion_cost = self._conflict_refiner_expert_cost(
                        cls_id, 'second', r_tracked_tracks, cls_detects, prior_iou_cost,
                        None, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
                dist_iou, _ = self.stage_aware_conflict_moe.refine(
                    tracks=r_tracked_tracks,
                    detections=cls_detects,
                    C_base=base_motion_cost,
                    C_expert=expert_motion_cost,
                    seq_name=self.seq_name or '',
                    frame_id=self.frame_id,
                    cls_id=cls_id,
                    stage='second',
                )
            elif getattr(self.opt, 'use_flow_moe_rerank', False):
                dist_iou = self._flow_moe_rerank_cost(
                    cls_id, 'second', r_tracked_tracks, cls_detects, prior_iou_cost,
                    None, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif self.geo_prior is not None or self.flow_moe is not None:
                dist_iou = prior_iou_cost
                if getattr(self.opt, 'geo_debug', False):
                    valid_count = sum(1 for track in r_tracked_tracks if getattr(track, 'geo_valid', False))
                    logger.info('Geo prior_iou_second frame {} cls {}: tracks={}, dets={}, geo_valid={}, source={}'.format(
                        self.frame_id,
                        cls_id,
                        len(r_tracked_tracks),
                        len(cls_detects),
                        valid_count,
                        'mixed' if 0 < valid_count < len(r_tracked_tracks) else
                        ('geo' if valid_count == len(r_tracked_tracks) and valid_count > 0 else 'kf')))
            else:
                dist_iou = base_iou_cost
            motion_cost = dist_iou.copy()

            matches, u_track, u_detection = matching.linear_assignment(dist_iou, thresh=0.8)
            self._write_association_debug_rows(
                cls_id, 'second', r_tracked_tracks, cls_detects, base_iou_cost,
                prior_iou_cost, motion_cost, dist_iou, matches, u_track, u_detection)

            for i_tracked, i_det in matches:
                track = r_tracked_tracks[i_tracked]
                det = cls_detects[i_det]
                if track.state == TrackState.Tracked:
                    track.update(det, self.frame_id)
                    activated_tracks_dict[cls_id].append(track)
                else:
                    track.re_activate(det, self.frame_id, new_id=False)
                    refined_tracks_dict[cls_id].append(track)

            """association the untrack to the low score detections"""

            second_tracked_tracks = [r_tracked_tracks[i] for i in u_track]
            dist_iou = matching.iou_distance(second_tracked_tracks, cls_detects_second)
            matches, u_track, u_detection_second = matching.linear_assignment(dist_iou, thresh=0.2)

            for i_tracked, i_det in matches:
                track = second_tracked_tracks[i_tracked]
                det = cls_detects_second[i_det]
                if track.state == TrackState.Tracked:
                    track.update(cls_detects_second[i_det], self.frame_id)
                    activated_tracks_dict[cls_id].append(track)  # for multi-class
                else:
                    track.re_activate(det, self.frame_id, new_id=False)
                    refined_tracks_dict[cls_id].append(track)

            for it in u_track:
                track = second_tracked_tracks[it]

                if track.state == TrackState.Lost:
                    continue

                if self.frame_id - track.end_frame != 1:
                    track.mark_lost()
                    lost_tracks_dict[cls_id].append(track)
                    continue

                if len(track.tlwh_deque) < 10: # 10 for frame1-2-3
                    track.mark_lost()
                    lost_tracks_dict[cls_id].append(track)
                    continue

                frame_id_1, tlwh_1 = track.tlwh_deque[-1]
                frame_id_2, tlwh_2 = track.tlwh_deque[-2]
                frame_id_3, tlwh_3 = track.tlwh_deque[-3]

                if not (frame_id_3 + 1 == frame_id_2 and frame_id_2 + 1 == frame_id_1):
                    track.mark_lost()
                    lost_tracks_dict[cls_id].append(track)
                    continue

                x, y, w, h = track.tlwh

                margin = -3
                if (
                        x <= margin or y <= margin or
                        (x + w) >= (width - margin) or
                        (y + h) >= (height - margin) and len(track.tlwh_deque) >0
                ):
                    track.mark_removed()
                    removed_tracks_dict[cls_id].append(track)
                    continue

                center_pred, size_curr = MCTrack.tlwh_to_center(track.tlwh)

                pred_off = matching.reid_motion_lost_det(
                    track, self.past_id_feature, self.past_reg, h_out, w_out, height, width
                )

                dist = np.sqrt(np.sum((center_pred - pred_off) ** 2))
                if dist <= 3                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   :
                    if len(cls_detects) > 0:
                        iou_dist_1 = 1 - matching.iou_distance([track], cls_detects)
                        min_dist_1 = iou_dist_1.max()
                    else:
                        min_dist_1 = 0

                    if len(cls_detects_second) > 0:
                        iou_dist_2 = 1 - matching.iou_distance([track], cls_detects_second)
                        min_dist_2 = iou_dist_2.max()
                    else:
                        min_dist_2 = 0

                    if min_dist_1 <= 2 and min_dist_2 <= 2:  # IOU < 0.2
                        # print(dist, min_dist_1, min_dist_2)
                        track.update_retrack(track.tlwh, self.frame_id)
                        activated_tracks_dict[cls_id].append(track)

                    else:
                        track.mark_lost()
                        lost_tracks_dict[cls_id].append(track)
                else:
                    track.mark_lost()
                    lost_tracks_dict[cls_id].append(track)

            '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
            cls_detects = [cls_detects[i] for i in u_detection]
            if self.geo_prior is not None and self.frame_id > 1:
                self.geo_prior.apply(
                    unconfirmed_dict[cls_id],
                    self.seq_name,
                    self.frame_id - 1,
                    self.frame_id,
                    img_0.shape,
                )
                if getattr(self.opt, 'geo_debug', False) and len(unconfirmed_dict[cls_id]) > 0:
                    valid_count = sum(1 for track in unconfirmed_dict[cls_id] if getattr(track, 'geo_valid', False))
                    fallback_count = len(unconfirmed_dict[cls_id]) - valid_count
                    confs = [getattr(track, 'geo_conf', 0.0)
                             for track in unconfirmed_dict[cls_id] if getattr(track, 'geo_valid', False)]
                    avg_conf = float(np.mean(confs)) if len(confs) > 0 else 0.0
                    logger.info('Geo prior unconfirmed frame {} cls {}: {}/{} valid'.format(
                        self.frame_id, cls_id, valid_count, len(unconfirmed_dict[cls_id])))
                    logger.info('Geo prior unconfirmed detail frame {} cls {}: avg_conf={:.3f}, fallback_to_kf={}'.format(
                        self.frame_id, cls_id, avg_conf, fallback_count))
            if (self.flow_moe is not None and not getattr(self.opt, 'use_flow_moe_rerank', False)
                    and not getattr(self.opt, 'use_conflict_moe', False)
                    and not getattr(self.opt, 'use_conflict_cost_refiner', False)
                    and not getattr(self.opt, 'use_conflict_refiner', False)
                    and not getattr(self.opt, 'use_stage_aware_conflict_moe', False)
                    and not getattr(self.opt, 'use_motion_source_moe', False)
                    and self.prev_img_0 is not None and self.frame_id > 1):
                packet, usage = self.flow_moe.apply(
                    unconfirmed_dict[cls_id],
                    self.prev_img_0,
                    img_0,
                    self.flow_router,
                    detections=cls_dets[:, :4] if len(cls_dets) > 0 else None,
                )
                if getattr(self.opt, 'flow_moe_debug', False) and len(unconfirmed_dict[cls_id]) > 0:
                    valid_count = sum(1 for track in unconfirmed_dict[cls_id]
                                      if getattr(track, 'flow_moe_valid', False))
                    logger.info('Flow-MoE unconfirmed frame {} cls {}: expert={}, valid={}/{}, reason={}'.format(
                        self.frame_id,
                        cls_id,
                        'usage {}'.format(usage),
                        valid_count,
                        len(unconfirmed_dict[cls_id]),
                        'per-track top1'))
                self._write_flow_moe_debug_row(
                    cls_id, 'unconfirmed', unconfirmed_dict[cls_id], packet, usage)
            dist_off = matching.reid_motion_unconfirmed(unconfirmed_dict[cls_id], cls_detects, self.past_id_feature,
                                                        self.past_reg, h_out, w_out, height, width)
            base_iou_cost = matching.iou_distance(unconfirmed_dict[cls_id], cls_detects)
            prior_iou_cost = matching.prior_iou_distance(unconfirmed_dict[cls_id], cls_detects)
            if use_conflict_cost_only:
                dist_iou = self._conflict_moe_assignment_cost(
                    cls_id, 'unconfirmed', unconfirmed_dict[cls_id], cls_detects, prior_iou_cost,
                    dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif use_stage_aware_conflict:
                base_motion_cost = prior_iou_cost * dist_off if self.geo_prior is not None else base_iou_cost * dist_off
                expert_motion_cost = None
                if getattr(self.opt, 'stage_aware_expert_mode', 'full') != 'safe_only':
                    expert_motion_cost = self._conflict_refiner_expert_cost(
                        cls_id, 'unconfirmed', unconfirmed_dict[cls_id], cls_detects, prior_iou_cost,
                        dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
                dist_iou, _ = self.stage_aware_conflict_moe.refine(
                    tracks=unconfirmed_dict[cls_id],
                    detections=cls_detects,
                    C_base=base_motion_cost,
                    C_expert=expert_motion_cost,
                    seq_name=self.seq_name or '',
                    frame_id=self.frame_id,
                    cls_id=cls_id,
                    stage='unconfirmed',
                )
            elif getattr(self.opt, 'use_flow_moe_rerank', False):
                dist_iou = self._flow_moe_rerank_cost(
                    cls_id, 'unconfirmed', unconfirmed_dict[cls_id], cls_detects, prior_iou_cost,
                    dist_off, img_0, cls_dets[:, :4] if len(cls_dets) > 0 else None)
            elif self.geo_prior is not None or self.flow_moe is not None:
                dist_iou = prior_iou_cost * dist_off
                if getattr(self.opt, 'geo_debug', False):
                    valid_count = sum(1 for track in unconfirmed_dict[cls_id] if getattr(track, 'geo_valid', False))
                    logger.info('Geo prior_iou_unconfirmed frame {} cls {}: tracks={}, dets={}, geo_valid={}, source={}'.format(
                        self.frame_id,
                        cls_id,
                        len(unconfirmed_dict[cls_id]),
                        len(cls_detects),
                        valid_count,
                        'mixed' if 0 < valid_count < len(unconfirmed_dict[cls_id]) else
                        ('geo' if valid_count == len(unconfirmed_dict[cls_id]) and valid_count > 0 else 'kf')))
            else:
                dist_iou = base_iou_cost * dist_off
            motion_cost = dist_iou.copy()
            matches, u_unconfirmed, u_detection = matching.linear_assignment(dist_iou, thresh=0.5)
            self._write_association_debug_rows(
                cls_id, 'unconfirmed', unconfirmed_dict[cls_id], cls_detects, base_iou_cost,
                prior_iou_cost, motion_cost, dist_iou, matches, u_unconfirmed, u_detection)

            for i_tracked, i_det in matches:
                unconfirmed_dict[cls_id][i_tracked].update(cls_detects[i_det], self.frame_id)
                activated_tracks_dict[cls_id].append(unconfirmed_dict[cls_id][i_tracked])
            for it in u_unconfirmed:
                track = unconfirmed_dict[cls_id][it]
                track.mark_removed()
                removed_tracks_dict[cls_id].append(track)

            """ Step 4: Init new tracks"""
            for i_new in u_detection:
                track = cls_detects[i_new]
                if track.score < self.det_thresh:
                    continue

                track.activate(self.kalman_filter, self.frame_id)
                activated_tracks_dict[cls_id].append(track)

            """ Step 5: Update state"""
            for track in self.lost_tracks_dict[cls_id]:
                if self.frame_id - track.end_frame > self.max_time_lost:
                    track.mark_removed()
                    removed_tracks_dict[cls_id].append(track)

            self.tracked_tracks_dict[cls_id] = [t for t in self.tracked_tracks_dict[cls_id] if
                                                t.state == TrackState.Tracked]
            self.tracked_tracks_dict[cls_id] = join_tracks(self.tracked_tracks_dict[cls_id],
                                                           activated_tracks_dict[cls_id])
            self.tracked_tracks_dict[cls_id] = join_tracks(self.tracked_tracks_dict[cls_id],
                                                           refined_tracks_dict[cls_id])
            self.lost_tracks_dict[cls_id] = sub_tracks(self.lost_tracks_dict[cls_id],
                                                       self.tracked_tracks_dict[cls_id])
            self.lost_tracks_dict[cls_id].extend(lost_tracks_dict[cls_id])
            self.lost_tracks_dict[cls_id] = sub_tracks(self.lost_tracks_dict[cls_id],
                                                       self.removed_tracks_dict[cls_id])
            self.removed_tracks_dict[cls_id].extend(removed_tracks_dict[cls_id])
            self.tracked_tracks_dict[cls_id], self.lost_tracks_dict[cls_id] = remove_duplicate_tracks(
                self.tracked_tracks_dict[cls_id],
                self.lost_tracks_dict[cls_id])

            # get scores of lost tracks
            output_tracks_dict[cls_id] = [track for track in self.tracked_tracks_dict[cls_id] if track.is_activated]

            logger.debug('===========Frame {}=========='.format(self.frame_id))
            logger.debug('Activated: {}'.format(
                [track.track_id for track in activated_tracks_dict[cls_id]]))
            logger.debug('Refind: {}'.format(
                [track.track_id for track in refined_tracks_dict[cls_id]]))
            logger.debug('Lost: {}'.format(
                [track.track_id for track in lost_tracks_dict[cls_id]]))
            logger.debug('Removed: {}'.format(
                [track.track_id for track in removed_tracks_dict[cls_id]]))

        self.prev_img_0 = img_0.copy()
        return output_tracks_dict

    def _conflict_refiner_expert_cost(self, cls_id, stage, tracks, detections, base_prior_iou,
                                      dist_off, img_0, raw_detections=None):
        base_cost = base_prior_iou.copy()
        if dist_off is not None:
            base_cost = base_cost * dist_off
        for track in tracks:
            base_prior = getattr(track, 'prior_tlwh', None)
            track.conflict_moe_base_prior_tlwh = (
                np.asarray(base_prior, dtype=float).copy()
                if base_prior is not None else np.asarray(track.tlwh, dtype=float).copy()
            )

        if (self.flow_moe is None or self.flow_router is None or self.prev_img_0 is None or
                self.frame_id <= 1 or len(tracks) == 0 or len(detections) == 0):
            return base_cost

        packet, usage = self.flow_moe.apply(
            tracks,
            self.prev_img_0,
            img_0,
            self.flow_router,
            detections=raw_detections,
        )
        if getattr(self.opt, 'flow_moe_debug', False):
            self._write_flow_moe_debug_row(cls_id, 'refiner_' + stage, tracks, packet, usage)

        for track in tracks:
            expert_prior = getattr(track, 'prior_tlwh', None)
            track.conflict_moe_expert_prior_tlwh = (
                np.asarray(expert_prior, dtype=float).copy()
                if expert_prior is not None else np.asarray(track.conflict_moe_base_prior_tlwh, dtype=float).copy()
            )
            track.prior_tlwh = np.asarray(track.conflict_moe_base_prior_tlwh, dtype=float).copy()
            track.prior_source = 'geo' if getattr(track, 'geo_valid', False) else 'kf'

        expert_iou = matching.prior_iou_distance(tracks, detections, attr='conflict_moe_expert_prior_tlwh')
        expert_cost = expert_iou.copy()
        if dist_off is not None:
            expert_cost = expert_cost * dist_off
        return expert_cost

    def _conflict_moe_assignment_cost(self, cls_id, stage, tracks, detections, base_prior_iou,
                                      dist_off, img_0, raw_detections=None):
        base_cost = base_prior_iou.copy()
        if dist_off is not None:
            base_cost = base_cost * dist_off
        for track in tracks:
            base_prior = getattr(track, 'prior_tlwh', None)
            track.conflict_moe_base_prior_tlwh = (
                np.asarray(base_prior, dtype=float).copy()
                if base_prior is not None else np.asarray(track.tlwh, dtype=float).copy()
            )
            track.conflict_moe_selected_expert = 'safe_keep_old'
            track.conflict_moe_routing_reason = ''
            track.conflict_moe_ambiguous = False
            track.conflict_moe_enabled = False
            track.conflict_moe_stopped_by_safe = False
            track.conflict_moe_delta_norm = 0.0
            track.conflict_moe_delta_min = 0.0
            track.conflict_moe_delta_max = 0.0
            track.conflict_moe_delta_norm_before = 0.0
            track.conflict_moe_delta_norm_after = 0.0
            track.conflict_moe_leverage_score = 0.0
            track.conflict_moe_confidence_scale = 0.0
            track.conflict_moe_max_delta_clip_applied = 0
            track.conflict_moe_ambiguity_score = 0.0
            track.conflict_moe_close_count = 0
            track.conflict_moe_competing_tracks = 0
            track.conflict_moe_expert_top1_det = -1
            track.conflict_moe_value_vulnerability_pass = 0
            track.conflict_moe_value_expert_advantage_pass = 0
            track.conflict_moe_value_harm_avoidance_pass = 0
            track.conflict_moe_value_no_effect_filter_pass = 0
            track.conflict_moe_value_final_enabled = 0
            track.conflict_moe_value_safe_reason = ''
            track.conflict_moe_value_original_expert = ''
            track.conflict_moe_value_expert_margin_gain = 0.0
            track.conflict_moe_value_delta_clear = 0
            track.conflict_moe_value21_vulnerability_score = 0.0
            track.conflict_moe_value21_expert_advantage_score = 0.0
            track.conflict_moe_value21_conflict_leverage_score = 0.0
            track.conflict_moe_value21_harm_risk_score = 0.0
            track.conflict_moe_value21_no_effect_risk_score = 0.0
            track.conflict_moe_value21_value_score = 0.0
            track.conflict_moe_value21_alpha_base = 0.0
            track.conflict_moe_value21_alpha_scale = 0.0
            track.conflict_moe_value21_alpha_final = 0.0
            track.conflict_moe_value21_hard_filter_reason = ''
            track.conflict_moe_value21_final_enabled = 0

        if (self.flow_moe is None or self.conflict_moe_router is None or
                self.conflict_moe_experts is None or self.prev_img_0 is None or
                self.frame_id <= 1 or len(tracks) == 0 or len(detections) == 0):
            return base_cost

        packet, usage = self.flow_moe.apply(
            tracks,
            self.prev_img_0,
            img_0,
            self.flow_router,
            detections=raw_detections,
        )
        if getattr(self.opt, 'flow_moe_debug', False):
            self._write_flow_moe_debug_row(cls_id, 'conflict_' + stage, tracks, packet, usage)

        for track in tracks:
            expert_prior = getattr(track, 'prior_tlwh', None)
            track.conflict_moe_expert_prior_tlwh = (
                np.asarray(expert_prior, dtype=float).copy()
                if expert_prior is not None else np.asarray(track.conflict_moe_base_prior_tlwh, dtype=float).copy()
            )
            track.prior_tlwh = np.asarray(track.conflict_moe_base_prior_tlwh, dtype=float).copy()
            track.prior_source = 'geo' if getattr(track, 'geo_valid', False) else 'kf'

        expert_iou = matching.prior_iou_distance(tracks, detections, attr='conflict_moe_expert_prior_tlwh')
        expert_cost = expert_iou.copy()
        if dist_off is not None:
            expert_cost = expert_cost * dist_off

        final_cost = base_cost.copy()
        competing = self._competing_track_counts(base_cost)
        det_scores = [float(getattr(det, 'score', 0.0)) for det in detections]
        for row, track in enumerate(tracks):
            route = self.conflict_moe_router.route(
                base_cost[row],
                competing[row] if row < len(competing) else 0,
                det_scores,
                track,
            )
            delta, delta_debug = self.conflict_moe_experts.delta_cost(
                route.get('selected_expert', 'safe_keep_old'),
                base_cost[row],
                expert_cost[row],
                route,
            )
            if getattr(self.opt, 'use_conflict_value_gate_v21', False):
                route = self.conflict_moe_router.apply_value_gate_v21(
                    route,
                    base_cost[row],
                    expert_cost[row],
                    delta,
                    delta_debug,
                    track,
                )
                delta = delta * float(route.get('value21_alpha_scale', 1.0))
            else:
                route = self.conflict_moe_router.apply_value_gate(
                    route,
                    base_cost[row],
                    expert_cost[row],
                    delta,
                    delta_debug,
                    track,
                )
            if not route.get('keep_old_stable', True):
                final_cost[row, :] = base_cost[row, :] + delta

            track.conflict_moe_selected_expert = route.get('selected_expert', 'safe_keep_old')
            track.conflict_moe_routing_reason = route.get('routing_reason', '')
            track.conflict_moe_ambiguous = bool(route.get('ambiguity_score', 0.0) > 0.0 and
                                                route.get('close_candidate_count', 0) > 0)
            track.conflict_moe_enabled = not bool(route.get('keep_old_stable', True))
            track.conflict_moe_stopped_by_safe = bool(route.get('stopped_by_safe', False))
            track.conflict_moe_ambiguity_score = float(route.get('ambiguity_score', 0.0))
            track.conflict_moe_base_gap = float(route.get('top1_top2_gap', 0.0))
            track.conflict_moe_close_count = int(route.get('close_candidate_count', 0))
            track.conflict_moe_competing_tracks = int(route.get('competing_tracks', 0))
            track.conflict_moe_detection_score_gap = float(route.get('detection_score_gap', 0.0))
            track.conflict_moe_expert_conf = float(route.get('expert_conf', 0.0))
            track.conflict_moe_flow_expert = route.get('flow_expert', '')
            track.conflict_moe_delta_norm = float(delta_debug.get('delta_norm', 0.0))
            track.conflict_moe_delta_min = float(delta_debug.get('delta_min', 0.0))
            track.conflict_moe_delta_max = float(delta_debug.get('delta_max', 0.0))
            track.conflict_moe_delta_norm_before = float(delta_debug.get('delta_norm_before', track.conflict_moe_delta_norm))
            track.conflict_moe_delta_norm_after = float(delta_debug.get('delta_norm_after', track.conflict_moe_delta_norm))
            track.conflict_moe_leverage_score = float(delta_debug.get('leverage_score', 0.0))
            track.conflict_moe_confidence_scale = float(delta_debug.get('confidence_scale', 0.0))
            track.conflict_moe_max_delta_clip_applied = int(delta_debug.get('max_delta_clip_applied', 0))
            track.conflict_moe_expert_top1_det = int(delta_debug.get('expert_top1_det', -1))
            track.conflict_moe_alpha = float(delta_debug.get('alpha', 0.0))
            track.conflict_moe_value_vulnerability_pass = int(route.get('value_vulnerability_pass', 0))
            track.conflict_moe_value_expert_advantage_pass = int(route.get('value_expert_advantage_pass', 0))
            track.conflict_moe_value_harm_avoidance_pass = int(route.get('value_harm_avoidance_pass', 0))
            track.conflict_moe_value_no_effect_filter_pass = int(route.get('value_no_effect_filter_pass', 0))
            track.conflict_moe_value_final_enabled = int(route.get('value_final_enabled', 0))
            track.conflict_moe_value_safe_reason = route.get('value_safe_reason', '')
            track.conflict_moe_value_original_expert = route.get('value_original_expert', '')
            track.conflict_moe_value_expert_margin_gain = float(route.get('value_expert_margin_gain', 0.0))
            track.conflict_moe_value_delta_clear = int(route.get('value_delta_clear', 0))
            track.conflict_moe_value21_vulnerability_score = float(route.get('value21_vulnerability_score', 0.0))
            track.conflict_moe_value21_expert_advantage_score = float(route.get('value21_expert_advantage_score', 0.0))
            track.conflict_moe_value21_conflict_leverage_score = float(route.get('value21_conflict_leverage_score', 0.0))
            track.conflict_moe_value21_harm_risk_score = float(route.get('value21_harm_risk_score', 0.0))
            track.conflict_moe_value21_no_effect_risk_score = float(route.get('value21_no_effect_risk_score', 0.0))
            track.conflict_moe_value21_value_score = float(route.get('value21_value_score', 0.0))
            track.conflict_moe_value21_alpha_base = float(route.get('value21_alpha_base', 0.0))
            track.conflict_moe_value21_alpha_scale = float(route.get('value21_alpha_scale', 0.0))
            track.conflict_moe_value21_alpha_final = float(route.get('value21_alpha_final', 0.0))
            track.conflict_moe_value21_hard_filter_reason = route.get('value21_hard_filter_reason', '')
            track.conflict_moe_value21_final_enabled = int(route.get('value21_final_enabled', 0))

        return final_cost

    @staticmethod
    def _competing_track_counts(cost_matrix):
        if cost_matrix is None or cost_matrix.size == 0 or cost_matrix.shape[1] == 0:
            return np.zeros((cost_matrix.shape[0] if cost_matrix is not None else 0,), dtype=int)
        finite = np.isfinite(cost_matrix)
        safe = np.where(finite, cost_matrix, np.inf)
        top_det = np.argmin(safe, axis=1)
        counts = {}
        for row, det in enumerate(top_det):
            if not np.isfinite(safe[row, det]):
                continue
            counts[int(det)] = counts.get(int(det), 0) + 1
        return np.asarray([counts.get(int(det), 0) for det in top_det], dtype=int)

    def _flow_moe_rerank_cost(self, cls_id, stage, tracks, detections, base_prior_iou,
                              dist_off, img_0, raw_detections=None):
        base_cost = base_prior_iou.copy()
        if dist_off is not None:
            base_cost = base_cost * dist_off
        for track in tracks:
            base_prior = getattr(track, 'prior_tlwh', None)
            track.flow_moe_rerank_base_prior_tlwh = (
                np.asarray(base_prior, dtype=float).copy()
                if base_prior is not None else np.asarray(track.tlwh, dtype=float).copy()
            )
            track.flow_moe_rerank_alpha = 0.0
            track.flow_moe_rerank_ambiguous = False
            track.flow_moe_rerank_ambiguity_score = 0.0
            track.flow_moe_rerank_close_count = 0
            track.flow_moe_rerank_applied = False
            track.flow_moe_rerank_stopped_by_kf = False

        if (self.flow_moe is None or self.prev_img_0 is None or self.frame_id <= 1 or
                len(tracks) == 0 or len(detections) == 0):
            return base_cost

        packet, usage = self.flow_moe.apply(
            tracks,
            self.prev_img_0,
            img_0,
            self.flow_router,
            detections=raw_detections,
        )
        if getattr(self.opt, 'flow_moe_debug', False):
            self._write_flow_moe_debug_row(cls_id, 'rerank_' + stage, tracks, packet, usage)

        for track in tracks:
            flow_prior = getattr(track, 'prior_tlwh', None)
            track.flow_moe_expert_prior_tlwh = (
                np.asarray(flow_prior, dtype=float).copy()
                if flow_prior is not None else np.asarray(track.flow_moe_rerank_base_prior_tlwh, dtype=float).copy()
            )
            track.prior_tlwh = np.asarray(track.flow_moe_rerank_base_prior_tlwh, dtype=float).copy()
            track.prior_source = 'geo' if getattr(track, 'geo_valid', False) else 'kf'

        expert_iou = matching.prior_iou_distance(tracks, detections, attr='flow_moe_expert_prior_tlwh')
        expert_cost = expert_iou.copy()
        if dist_off is not None:
            expert_cost = expert_cost * dist_off

        final_cost = base_cost.copy()
        gap_tau = float(getattr(self.opt, 'flow_moe_rerank_gap_tau', 0.05))
        close_tau = float(getattr(self.opt, 'flow_moe_rerank_close_tau', 0.03))
        max_alpha = float(getattr(self.opt, 'flow_moe_rerank_max_alpha', 0.35))
        min_conf = float(getattr(self.opt, 'flow_moe_rerank_min_conf', 0.20))

        for row, track in enumerate(tracks):
            if base_cost.shape[1] == 0:
                continue
            row_cost = np.asarray(base_cost[row], dtype=float)
            finite = np.isfinite(row_cost)
            if not np.any(finite):
                continue
            finite_cost = row_cost[finite]
            order = np.argsort(finite_cost)
            top1 = float(finite_cost[order[0]])
            top2 = float(finite_cost[order[1]]) if len(order) > 1 else top1 + gap_tau
            gap = max(0.0, top2 - top1)
            close_count = int(np.sum(finite_cost <= top1 + close_tau))
            gap_score = max(0.0, (gap_tau - gap) / max(gap_tau, 1e-12))
            close_score = min(1.0, max(0, close_count - 1) / 3.0)
            crowd_score = min(1.0, max(0, len(detections) - 1) / 20.0)
            ambiguity = max(gap_score, 0.7 * close_score, 0.3 * crowd_score)
            ambiguous = bool(gap < gap_tau or close_count > 1)
            conf = float(getattr(track, 'flow_moe_conf', 0.0))
            expert = getattr(track, 'flow_moe_expert', 'kf')
            alpha = 0.0
            stopped_by_kf = False
            if ambiguous:
                if expert != 'kf' and conf >= min_conf:
                    alpha = max_alpha * ambiguity * min(1.0, conf)
                else:
                    stopped_by_kf = True
            if alpha > 0.0:
                final_cost[row, :] = (1.0 - alpha) * base_cost[row, :] + alpha * expert_cost[row, :]

            track.flow_moe_rerank_alpha = float(alpha)
            track.flow_moe_rerank_ambiguous = ambiguous
            track.flow_moe_rerank_ambiguity_score = float(ambiguity)
            track.flow_moe_rerank_base_gap = float(gap)
            track.flow_moe_rerank_close_count = close_count
            track.flow_moe_rerank_applied = bool(alpha > 0.0)
            track.flow_moe_rerank_stopped_by_kf = stopped_by_kf

        return final_cost

    def _write_association_debug_rows(self, cls_id, stage, tracks, detections,
                                      base_iou_cost, prior_iou_cost, motion_cost,
                                      final_cost, matches, unmatched_tracks,
                                      unmatched_dets):
        path = getattr(self.opt, 'association_debug_file', '')
        if not path:
            return
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        match_by_track = {}
        if matches is not None and len(matches) > 0:
            for i_track, i_det in matches:
                match_by_track[int(i_track)] = int(i_det)
        unmatched_tracks = set(int(i) for i in unmatched_tracks)
        unmatched_dets = set(int(i) for i in unmatched_dets)

        def _box_str(box):
            if box is None:
                return ''
            arr = np.asarray(box, dtype=float).reshape(-1)
            return '|'.join('{:.3f}'.format(float(v)) for v in arr[:4])

        def _top_stats(cost, row_idx):
            if cost is None or cost.size == 0 or cost.shape[1] == 0:
                return -1, 0.0, -1, 0.0, 0.0
            row = np.asarray(cost[row_idx], dtype=float)
            order = np.argsort(row)
            top1 = int(order[0])
            top1_cost = float(row[top1])
            if len(order) > 1:
                top2 = int(order[1])
                top2_cost = float(row[top2])
                gap = float(top2_cost - top1_cost)
            else:
                top2 = -1
                top2_cost = 0.0
                gap = 0.0
            return top1, top1_cost, top2, top2_cost, gap

        rows = []
        for i_track, track in enumerate(tracks):
            kf_tlwh = np.asarray(track.tlwh, dtype=float)
            prior = getattr(track, 'prior_tlwh', None)
            prior_tlwh = np.asarray(prior, dtype=float) if prior is not None else kf_tlwh.copy()
            kf_center = kf_tlwh[:2] + 0.5 * kf_tlwh[2:]
            prior_center = prior_tlwh[:2] + 0.5 * prior_tlwh[2:]
            center_delta = float(np.linalg.norm(prior_center - kf_center))
            size_delta = float(np.linalg.norm(prior_tlwh[2:] - kf_tlwh[2:]))

            base_top1, base_top1_cost, base_top2, base_top2_cost, base_gap = _top_stats(base_iou_cost, i_track)
            prior_top1, prior_top1_cost, prior_top2, prior_top2_cost, prior_gap = _top_stats(prior_iou_cost, i_track)
            final_top1, final_top1_cost, final_top2, final_top2_cost, final_gap = _top_stats(final_cost, i_track)
            motion_top1, motion_top1_cost, motion_top2, motion_top2_cost, motion_gap = _top_stats(motion_cost, i_track)

            assigned = match_by_track.get(i_track, -1)
            det = detections[assigned] if assigned >= 0 and assigned < len(detections) else None
            debug = getattr(track, 'flow_moe_debug', {}) or {}
            expert = getattr(track, 'flow_moe_expert', '')
            if not expert:
                expert = 'geo' if getattr(track, 'geo_valid', False) else 'kf'

            rows.append({
                'seq': self.seq_name or '',
                'frame': self.frame_id,
                'cls_id': cls_id,
                'stage': stage,
                'track_row': i_track,
                'track_id': getattr(track, 'track_id', -1),
                'track_state': getattr(track, 'state', -1),
                'det_count': len(detections),
                'matched': int(assigned >= 0),
                'unmatched_track': int(i_track in unmatched_tracks),
                'assigned_det_row': assigned,
                'assigned_det_index': getattr(det, 'det_index', -1) if det is not None else -1,
                'assigned_det_score': float(getattr(det, 'score', 0.0)) if det is not None else 0.0,
                'unmatched_det_count': len(unmatched_dets),
                'expert': expert,
                'prior_source': getattr(track, 'prior_source', ''),
                'prior_type': getattr(track, 'flow_moe_prior_type', ''),
                'flow_conf': float(getattr(track, 'flow_moe_conf', 0.0)),
                'geo_valid': int(getattr(track, 'geo_valid', False)),
                'geo_conf': float(getattr(track, 'geo_conf', 0.0)),
                'routing_reason': str(debug.get('routing_reason', '')),
                'fallback_reason': str(debug.get('fallback_reason', '')),
                'max_score': float(debug.get('max_score', 0.0)),
                'top1_top2_gap': float(debug.get('top1_top2_gap', 0.0)),
                'residual_magnitude': float(debug.get('residual_magnitude', 0.0)),
                'direction_consistency': float(debug.get('direction_consistency', 0.0)),
                'rerank_ambiguous': int(getattr(track, 'flow_moe_rerank_ambiguous', False)),
                'rerank_ambiguity_score': float(getattr(track, 'flow_moe_rerank_ambiguity_score', 0.0)),
                'rerank_alpha': float(getattr(track, 'flow_moe_rerank_alpha', 0.0)),
                'rerank_applied': int(getattr(track, 'flow_moe_rerank_applied', False)),
                'rerank_stopped_by_kf': int(getattr(track, 'flow_moe_rerank_stopped_by_kf', False)),
                'rerank_base_gap': float(getattr(track, 'flow_moe_rerank_base_gap', 0.0)),
                'rerank_close_count': int(getattr(track, 'flow_moe_rerank_close_count', 0)),
                'conflict_selected_expert': getattr(track, 'conflict_moe_selected_expert', ''),
                'conflict_routing_reason': getattr(track, 'conflict_moe_routing_reason', ''),
                'conflict_ambiguous': int(getattr(track, 'conflict_moe_ambiguous', False)),
                'conflict_enabled': int(getattr(track, 'conflict_moe_enabled', False)),
                'conflict_stopped_by_safe': int(getattr(track, 'conflict_moe_stopped_by_safe', False)),
                'conflict_ambiguity_score': float(getattr(track, 'conflict_moe_ambiguity_score', 0.0)),
                'conflict_base_gap': float(getattr(track, 'conflict_moe_base_gap', 0.0)),
                'conflict_close_count': int(getattr(track, 'conflict_moe_close_count', 0)),
                'conflict_competing_tracks': int(getattr(track, 'conflict_moe_competing_tracks', 0)),
                'conflict_detection_score_gap': float(getattr(track, 'conflict_moe_detection_score_gap', 0.0)),
                'conflict_expert_conf': float(getattr(track, 'conflict_moe_expert_conf', 0.0)),
                'conflict_flow_expert': getattr(track, 'conflict_moe_flow_expert', ''),
                'conflict_delta_norm': float(getattr(track, 'conflict_moe_delta_norm', 0.0)),
                'conflict_delta_min': float(getattr(track, 'conflict_moe_delta_min', 0.0)),
                'conflict_delta_max': float(getattr(track, 'conflict_moe_delta_max', 0.0)),
                'conflict_delta_norm_before': float(getattr(track, 'conflict_moe_delta_norm_before', 0.0)),
                'conflict_delta_norm_after': float(getattr(track, 'conflict_moe_delta_norm_after', 0.0)),
                'conflict_leverage_score': float(getattr(track, 'conflict_moe_leverage_score', 0.0)),
                'conflict_confidence_scale': float(getattr(track, 'conflict_moe_confidence_scale', 0.0)),
                'conflict_max_delta_clip_applied': int(getattr(track, 'conflict_moe_max_delta_clip_applied', 0)),
                'conflict_expert_top1_det': int(getattr(track, 'conflict_moe_expert_top1_det', -1)),
                'conflict_alpha': float(getattr(track, 'conflict_moe_alpha', 0.0)),
                'value_vulnerability_pass': int(getattr(track, 'conflict_moe_value_vulnerability_pass', 0)),
                'value_expert_advantage_pass': int(getattr(track, 'conflict_moe_value_expert_advantage_pass', 0)),
                'value_harm_avoidance_pass': int(getattr(track, 'conflict_moe_value_harm_avoidance_pass', 0)),
                'value_no_effect_filter_pass': int(getattr(track, 'conflict_moe_value_no_effect_filter_pass', 0)),
                'value_final_enabled': int(getattr(track, 'conflict_moe_value_final_enabled', 0)),
                'value_safe_reason': getattr(track, 'conflict_moe_value_safe_reason', ''),
                'value_original_expert': getattr(track, 'conflict_moe_value_original_expert', ''),
                'value_expert_margin_gain': float(getattr(track, 'conflict_moe_value_expert_margin_gain', 0.0)),
                'value_delta_clear': int(getattr(track, 'conflict_moe_value_delta_clear', 0)),
                'value21_vulnerability_score': float(getattr(track, 'conflict_moe_value21_vulnerability_score', 0.0)),
                'value21_expert_advantage_score': float(getattr(track, 'conflict_moe_value21_expert_advantage_score', 0.0)),
                'value21_conflict_leverage_score': float(getattr(track, 'conflict_moe_value21_conflict_leverage_score', 0.0)),
                'value21_harm_risk_score': float(getattr(track, 'conflict_moe_value21_harm_risk_score', 0.0)),
                'value21_no_effect_risk_score': float(getattr(track, 'conflict_moe_value21_no_effect_risk_score', 0.0)),
                'value21_value_score': float(getattr(track, 'conflict_moe_value21_value_score', 0.0)),
                'value21_alpha_base': float(getattr(track, 'conflict_moe_value21_alpha_base', 0.0)),
                'value21_alpha_scale': float(getattr(track, 'conflict_moe_value21_alpha_scale', 0.0)),
                'value21_alpha_final': float(getattr(track, 'conflict_moe_value21_alpha_final', 0.0)),
                'value21_hard_filter_reason': getattr(track, 'conflict_moe_value21_hard_filter_reason', ''),
                'value21_final_enabled': int(getattr(track, 'conflict_moe_value21_final_enabled', 0)),
                'prior_center_delta': center_delta,
                'prior_size_delta': size_delta,
                'prior_changed': int(center_delta > 1e-6 or size_delta > 1e-6),
                'base_top1_det': base_top1,
                'base_top1_cost': base_top1_cost,
                'base_top2_det': base_top2,
                'base_top2_cost': base_top2_cost,
                'base_top_gap': base_gap,
                'prior_top1_det': prior_top1,
                'prior_top1_cost': prior_top1_cost,
                'prior_top2_det': prior_top2,
                'prior_top2_cost': prior_top2_cost,
                'prior_top_gap': prior_gap,
                'motion_top1_det': motion_top1,
                'motion_top1_cost': motion_top1_cost,
                'motion_top2_det': motion_top2,
                'motion_top2_cost': motion_top2_cost,
                'motion_top_gap': motion_gap,
                'final_top1_det': final_top1,
                'final_top1_cost': final_top1_cost,
                'final_top2_det': final_top2,
                'final_top2_cost': final_top2_cost,
                'final_top_gap': final_gap,
                'prior_cost_delta_top1': prior_top1_cost - base_top1_cost,
                'final_cost_delta_top1': final_top1_cost - base_top1_cost,
                'prior_changed_top1': int(prior_top1 != base_top1),
                'final_changed_top1': int(final_top1 != base_top1),
                'assigned_equals_base_top1': int(assigned == base_top1),
                'assigned_equals_prior_top1': int(assigned == prior_top1),
                'assigned_equals_final_top1': int(assigned == final_top1),
                'kf_tlwh': _box_str(kf_tlwh),
                'prior_tlwh': _box_str(prior_tlwh),
                'assigned_det_tlwh': _box_str(det.tlwh if det is not None else None),
            })

        if not rows:
            return
        fieldnames = list(rows[0].keys())
        file_exists = os.path.isfile(path) and os.path.getsize(path) > 0
        with open(path, 'a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _write_flow_moe_debug_row(self, cls_id, pool_name, tracks, packet, usage):
        if not self.flow_moe_debug_file:
            return
        features = packet.get('features', {}) if packet is not None else {}
        total = len(tracks)
        residual_changed = 0
        kf_gap_fallback = 0
        gaps = []
        max_scores = []
        for track in tracks:
            debug = getattr(track, 'flow_moe_debug', {}) or {}
            if getattr(track, 'flow_moe_expert', 'kf') == 'residual_flow':
                residual_mag = float(debug.get('residual_magnitude', 0.0))
                if residual_mag > 1e-6:
                    residual_changed += 1
            if getattr(track, 'flow_moe_expert', 'kf') == 'kf':
                reason = str(debug.get('fallback_reason', ''))
                if 'top1_top2_gap' in reason:
                    kf_gap_fallback += 1
            if 'top1_top2_gap' in debug:
                gaps.append(float(debug.get('top1_top2_gap', 0.0)))
            if 'max_score' in debug:
                max_scores.append(float(debug.get('max_score', 0.0)))
        row = {
            'seq': self.seq_name or '',
            'frame': self.frame_id,
            'cls_id': cls_id,
            'pool': pool_name,
            'total_tracks': total,
            'affine_lk_gmc': usage.get('affine_lk_gmc', 0),
            'homography': usage.get('homography', 0),
            'residual_flow': usage.get('residual_flow', 0),
            'kf': usage.get('kf', 0),
            'fallback_ratio': float(usage.get('kf', 0)) / float(max(total, 1)),
            'residual_changed': residual_changed,
            'kf_gap_fallback': kf_gap_fallback,
            'median_top1_top2_gap': float(np.median(gaps)) if len(gaps) > 0 else 0.0,
            'median_max_score': float(np.median(max_scores)) if len(max_scores) > 0 else 0.0,
            'g_inlier_ratio': float(features.get('g_inlier_ratio', 0.0)),
            'h_inlier_ratio': float(features.get('h_inlier_ratio', 0.0)),
            'residual_magnitude': float(features.get('residual_magnitude', 0.0)),
            'direction_consistency': float(features.get('direction_consistency', 0.0)),
            'local_spatial_sanity': float(features.get('local_spatial_sanity', 0.0)),
        }
        fieldnames = list(row.keys())
        path = self.flow_moe_debug_file
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        file_exists = os.path.isfile(path) and os.path.getsize(path) > 0
        with open(path, 'a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

def join_tracks(t_list_a, t_list_b):
    """
    join two track lists
    :param t_list_a:
    :param t_list_b:
    :return:
    """
    exists = {}
    res = []
    for t in t_list_a:
        exists[t.track_id] = 1
        res.append(t)
    for t in t_list_b:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_tracks(t_list_a, t_list_b):
    tracks = {}
    for t in t_list_a:
        tracks[t.track_id] = t
    for t in t_list_b:
        tid = t.track_id
        if tracks.get(tid, 0):
            del tracks[tid]
    return list(tracks.values())


def remove_duplicate_tracks(tracks_a, tracks_b):
    p_dist = matching.iou_distance(tracks_a, tracks_b)
    pairs = np.where(p_dist < 0.15)
    dup_a, dup_b = list(), list()

    for p, q in zip(*pairs):
        time_p = tracks_a[p].frame_id - tracks_a[p].start_frame
        time_q = tracks_b[q].frame_id - tracks_b[q].start_frame
        if time_p > time_q:
            dup_b.append(q)
        else:
            dup_a.append(p)

    res_a = [t for i, t in enumerate(tracks_a) if not i in dup_a]
    res_b = [t for i, t in enumerate(tracks_b) if not i in dup_b]

    return res_a, res_b
