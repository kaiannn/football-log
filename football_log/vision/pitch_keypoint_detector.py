"""Pitch keypoint detection using Roboflow's football-pitch-detection.pt (YOLOv8x-pose).

Detects up to 32 labeled keypoints on the pitch.  Returns them as a numpy array
of shape (N, 2) in pixel coordinates together with a confidence vector, and
optionally computes a per-frame homography to world coordinates.

Standard pitch layout (FIFA 105 × 68 m) — 32 keypoint world positions indexed 0-31
following Roboflow's SoccerPitchConfiguration.vertices ordering
(see roboflow/sports configs/soccer.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore

# World coordinates for each of the 32 pitch keypoints (x_m, y_m), following
# Roboflow's SoccerPitchConfiguration.vertices ordering (0-indexed):
#
#   0-12   左底线 + 左禁区 / 左球门区
#   13-16  中线 + 中圈（近/远边线两侧）
#   17-29  右禁区 / 右球门区 + 右底线
#   30-31  中圈（左/右两侧）
#
# 坐标系：原点在一条底线与近边线的交点，x 沿底线到对面底线 (0..length_m)，
# y 沿边线 (0..width_m)。标记尺寸采用 FIFA 规则（禁区 16.5m×40.32m、
# 球门区 5.5m×18.32m、点球点 11m、中圈半径 9.15m）。
#
# 之前的实现只填了 8/32 个点且全在右半场，index 语义也与模型实际输出错位，
# 导致左半场镜头无法拟合单应、右半场单应退化外推。这里用完整表替换。


def make_pitch_kp_world(length_m: float = 105.0, width_m: float = 68.0) -> np.ndarray:
    """生成 32 个关键点的世界坐标表（米），Roboflow 关键点顺序。

    参考 roboflow/sports 的 `SoccerPitchConfiguration.vertices` 顺序，
    按 FIFA 标准尺寸适配到 `length_m × width_m` 球场。
    """
    L = float(length_m)
    W = float(width_m)
    pa_d, pa_h = 16.5, 40.32 / 2.0   # 禁区深度 / 半宽
    ga_d, ga_h = 5.5, 18.32 / 2.0    # 球门区深度 / 半宽
    ps = 11.0                         # 点球点距底线
    cc = 9.15                         # 中圈半径
    hw = L / 2.0                      # 中线 x
    cy = W / 2.0                      # 中线 y

    return np.array([
        (0.0, 0.0),            #  0  角（近边线×左底线）
        (0.0, cy - pa_h),      #  1  左底线×禁区近边
        (0.0, cy - ga_h),      #  2  左底线×球门区近边
        (0.0, cy + ga_h),      #  3  左底线×球门区远边
        (0.0, cy + pa_h),      #  4  左底线×禁区远边
        (0.0, W),              #  5  角（远边线×左底线）
        (ga_d, cy - ga_h),     #  6  左球门区近边内角
        (ga_d, cy + ga_h),     #  7  左球门区远边内角
        (ps, cy),              #  8  左点球点
        (pa_d, cy - pa_h),     #  9  左禁区近边内角
        (pa_d, cy - ga_h),     # 10  左禁区×球门区近边
        (pa_d, cy + ga_h),     # 11  左禁区×球门区远边
        (pa_d, cy + pa_h),     # 12  左禁区远边内角
        (hw, 0.0),             # 13  中线×近边线
        (hw, cy - cc),         # 14  中圈近边
        (hw, cy + cc),         # 15  中圈远边
        (hw, W),               # 16  中线×远边线
        (L - pa_d, cy - pa_h), # 17  右禁区近边内角
        (L - pa_d, cy - ga_h), # 18  右禁区×球门区近边
        (L - pa_d, cy + ga_h), # 19  右禁区×球门区远边
        (L - pa_d, cy + pa_h), # 20  右禁区远边内角
        (L - ps, cy),          # 21  右点球点
        (L - ga_d, cy - ga_h), # 22  右球门区近边内角
        (L - ga_d, cy + ga_h), # 23  右球门区远边内角
        (L, 0.0),              # 24  角（近边线×右底线）
        (L, cy - pa_h),        # 25  右底线×禁区近边
        (L, cy - ga_h),        # 26  右底线×球门区近边
        (L, cy + ga_h),        # 27  右底线×球门区远边
        (L, cy + pa_h),        # 28  右底线×禁区远边
        (L, W),                # 29  角（远边线×右底线）
        (hw - cc, cy),         # 30  中圈左
        (hw + cc, cy),         # 31  中圈右
    ], dtype=np.float32)


# 默认 105×68 米（FIFA）球场的关键点世界坐标表。
PITCH_KP_WORLD: np.ndarray = make_pitch_kp_world()


class PitchKeypointDetector:
    """Wraps football-pitch-detection.pt and returns per-frame homography.

    Usage:
        det = PitchKeypointDetector("runs/roboflow/football-pitch-detection.pt")
        H, kps, confs = det.detect(frame)
        # H is (3,3) or None; kps is (N,2) pixel coords; confs is (N,)
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.3,
        imgsz: int = 640,
        length_m: float = 105.0,
        width_m: float = 68.0,
    ):
        if YOLO is None:
            raise RuntimeError("ultralytics not installed")
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self._kp_world = make_pitch_kp_world(length_m, width_m)

    def detect(
        self, frame: np.ndarray
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Run inference on one frame.

        Returns:
            H       : (3,3) homography pixel→world_m, or None if not enough points
            kps_px  : (N,2) detected keypoints in pixel coords
            kp_conf : (N,) confidence per keypoint
        """
        results = self.model(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)
        if not results or results[0].keypoints is None:
            return None, np.empty((0, 2)), np.empty((0,))

        kp_data = results[0].keypoints
        # xy: (num_instances, num_kps, 2), conf: (num_instances, num_kps)
        if kp_data.xy is None or len(kp_data.xy) == 0:
            return None, np.empty((0, 2)), np.empty((0,))

        # Take the highest-confidence detection if multiple instances returned.
        xy   = kp_data.xy.cpu().numpy()    # (instances, kps, 2)
        conf = kp_data.conf.cpu().numpy() if kp_data.conf is not None else np.ones(xy.shape[:2])

        best = int(conf.mean(axis=1).argmax())
        kps_px  = xy[best]    # (num_kps, 2)
        kp_conf = conf[best]  # (num_kps,)

        H = self._compute_homography(kps_px, kp_conf)
        if H is not None and not self._within_pitch_extent(H, frame):
            H = None
        return H, kps_px, kp_conf

    def _compute_homography(
        self, kps_px: np.ndarray, kp_conf: np.ndarray, min_pts: int = 4
    ) -> Optional[np.ndarray]:
        n = min(len(kps_px), len(self._kp_world))
        src, dst = [], []
        for i in range(n):
            wx, wy = self._kp_world[i]
            if np.isnan(wx) or np.isnan(wy):
                continue  # index not yet calibrated
            if kp_conf[i] < self.conf:
                continue
            px, py = kps_px[i]
            if px < 1 and py < 1:
                continue  # model outputs (0,0) for undetected keypoints
            src.append([px, py])
            dst.append([wx, wy])

        if len(src) < min_pts:
            return None

        src_arr = np.array(src, dtype=np.float32)
        dst_arr = np.array(dst, dtype=np.float32)
        # Tight RANSAC threshold (2m) — our confirmed points reproject < 1m,
        # so any inlier with > 2m error is a misdetection.
        H, mask = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 2.0)
        if H is None or mask is None or mask.sum() < min_pts:
            return None
        if not _is_valid_homography(H):
            return None
        return H

    def _within_pitch_extent(self, H: np.ndarray, frame: np.ndarray, margin: float = 4.0) -> bool:
        """宽松边界检查：H 把整帧（含内部网格）投到世界平面后不应远超球场。

        用网格而非仅四角——单应矩阵的消失线若穿过画面，四角可能仍在界内、
        内部点却外推到 ±数千米。网格采样能拦住这种退化矩阵。用 4× 球场尺寸
        做容差（摄像机可拍到球场外区域）。
        """
        h, w = frame.shape[:2]
        L = float(self._kp_world[:, 0].max())
        W = float(self._kp_world[:, 1].max())
        grid_y = np.linspace(0, h, 7)
        grid_x = np.linspace(0, w, 7)
        xs, ys = np.meshgrid(grid_x, grid_y)
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
        world = cv2.perspectiveTransform(pts[None], np.asarray(H, dtype=np.float32))[0]
        if not np.isfinite(world).all():
            return False
        if (np.abs(world[:, 0]) > margin * L).any() or (np.abs(world[:, 1]) > margin * W).any():
            return False
        return True


def _is_valid_homography(H: np.ndarray) -> bool:
    """基本有效性检查：有限、可逆、行列式非退化。

    拦截 findHomography 在关键点近共线/分布极差时返回的近奇异矩阵。
    """
    if H is None:
        return False
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        return False
    if abs(H[2, 2]) < 1e-12:
        return False
    det = float(np.linalg.det(H))
    if not np.isfinite(det) or abs(det) < 1e-6:
        return False
    return True
