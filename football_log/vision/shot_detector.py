"""基于 HSV 直方图差异的镜头切换（硬切）检测。

广播足球几乎全是硬切。相邻帧颜色直方图距离会瞬间剧变，而正常摇镜/变焦
是渐变的。成本约 1ms/帧，无需 GPU。
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class ShotDetector:
    """硬切检测：HSV 直方图卡方距离 + 中位数自适应阈值。"""

    def __init__(
        self,
        bins: tuple = (8, 8, 8),
        window: int = 60,
        scale_factor: float = 6.0,
        min_dist: float = 0.4,
        refractory_frames: int = 3,
    ):
        self._bins = bins
        self._window = window
        self._scale_factor = scale_factor
        self._min_dist = min_dist
        self._refractory = refractory_frames
        self._prev_hist = None
        self._dists: deque = deque(maxlen=window)
        self._since_cut = refractory_frames
        self.n_cuts = 0

    @staticmethod
    def _hist(frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, (8, 8, 8), [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    def update(self, frame_bgr: np.ndarray) -> bool:
        """输入一帧，返回 True 表示当前帧是新镜头的第一帧（检测到硬切）。"""
        hist = self._hist(frame_bgr)
        self._since_cut += 1
        if self._prev_hist is None:
            self._prev_hist = hist
            return False

        d = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CHISQR))
        self._prev_hist = hist
        self._dists.append(d)

        if len(self._dists) < 10:  # 预热
            return False

        med = float(np.median(self._dists))
        thr = max(med * self._scale_factor, self._min_dist)
        if d > thr and self._since_cut >= self._refractory:
            self._since_cut = 0
            self.n_cuts += 1
            return True
        return False
