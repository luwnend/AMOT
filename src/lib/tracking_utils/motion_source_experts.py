import numpy as np


def tlwh_to_tlbr(tlwh):
    x, y, w, h = np.asarray(tlwh, dtype=float)
    return np.asarray([x, y, x + w, y + h], dtype=float)


def tlwh_to_corners(tlwh):
    x, y, w, h = np.asarray(tlwh, dtype=float)
    return np.asarray([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def corners_to_tlwh(corners):
    pts = np.asarray(corners, dtype=float)
    x1, y1 = np.min(pts, axis=0)
    x2, y2 = np.max(pts, axis=0)
    return np.asarray([x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)], dtype=float)


class MotionSourceExperts(object):
    """Motion cost experts for replacing AMOT first-association C_IOU."""

    @staticmethod
    def compute_kf_cost(C_IOU):
        return np.asarray(C_IOU, dtype=float).copy()

    def compute_camera_cost(self, tracks, detections, global_cue):
        boxes = self.camera_boxes(tracks, global_cue)
        return self.iou_cost_from_tlwh(boxes, [self.track_tlwh(det) for det in detections])

    def compute_local_object_cost(self, tracks, detections, global_cue, local_cues):
        cam_boxes = self.camera_boxes(tracks, global_cue)
        boxes = []
        for idx, cam in enumerate(cam_boxes):
            cue = local_cues[idx] if idx < len(local_cues) else None
            box = np.asarray(cam, dtype=float).copy()
            if cue is not None and cue.valid:
                box[0] += float(cue.residual_dx)
                box[1] += float(cue.residual_dy)
            boxes.append(box)
        return self.iou_cost_from_tlwh(boxes, [self.track_tlwh(det) for det in detections])

    def camera_boxes(self, tracks, global_cue):
        boxes = []
        affine = getattr(global_cue, "affine_matrix", None)
        for track in tracks:
            prev = self.prev_track_tlwh(track)
            if affine is None:
                boxes.append(np.asarray(prev, dtype=float).copy())
            else:
                boxes.append(self.warp_tlwh_affine(prev, affine))
        return boxes

    @staticmethod
    def warp_tlwh_affine(tlwh, affine):
        corners = tlwh_to_corners(tlwh)
        A = np.asarray(affine, dtype=float)
        warped = corners.dot(A[:, :2].T) + A[:, 2]
        return corners_to_tlwh(warped)

    @staticmethod
    def prev_track_tlwh(track):
        history = getattr(track, "tlwh_deque", None)
        if history is not None and len(history) > 0:
            return np.asarray(history[-1][1], dtype=float).copy()
        prev = getattr(track, "curr_tlwh", None)
        if prev is not None:
            return np.asarray(prev, dtype=float).copy()
        return np.asarray(track.tlwh, dtype=float).copy()

    @staticmethod
    def track_tlwh(track):
        return np.asarray(track.tlwh, dtype=float).copy()

    @staticmethod
    def iou_cost_from_tlwh(track_boxes, det_boxes):
        rows = len(track_boxes)
        cols = len(det_boxes)
        if rows == 0 or cols == 0:
            return np.zeros((rows, cols), dtype=float)
        a = np.asarray([tlwh_to_tlbr(box) for box in track_boxes], dtype=float)
        b = np.asarray([tlwh_to_tlbr(box) for box in det_boxes], dtype=float)
        cost = np.ones((rows, cols), dtype=float)
        for i in range(rows):
            ax1, ay1, ax2, ay2 = a[i]
            a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            for j in range(cols):
                bx1, by1, bx2, by2 = b[j]
                ix1 = max(ax1, bx1)
                iy1 = max(ay1, by1)
                ix2 = min(ax2, bx2)
                iy2 = min(ay2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                union = a_area + b_area - inter
                iou = inter / union if union > 0 else 0.0
                cost[i, j] = 1.0 - iou
        return np.clip(cost, 0.0, 1.0)
