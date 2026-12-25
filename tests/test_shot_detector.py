"""ShotDetector 硬切检测单元测试。"""

from __future__ import annotations

import numpy as np

from football_log.vision.shot_detector import ShotDetector


def _frame(value: int) -> np.ndarray:
    return np.full((180, 320, 3), value, dtype=np.uint8)


def test_identical_frames_never_cut():
    sd = ShotDetector()
    f = _frame(100)
    for _ in range(15):
        assert sd.update(f) is False
    assert sd.n_cuts == 0


def test_sudden_scene_change_is_cut():
    sd = ShotDetector()
    a = _frame(40)    # 暗
    b = _frame(200)   # 亮
    for _ in range(12):
        assert sd.update(a) is False
    assert sd.update(b) is True
    assert sd.n_cuts == 1


def test_refractory_suppresses_repeat_trigger():
    sd = ShotDetector()
    a = _frame(40)
    b = _frame(200)
    for _ in range(12):
        sd.update(a)
    assert sd.update(b) is True
    # 切镜后几帧内不应再次触发
    assert sd.update(b) is False
    assert sd.update(b) is False
    assert sd.n_cuts == 1


def test_chisq_distance_ordering():
    """相同帧距离为零，差异巨大帧距离显著大于零。"""
    sd = ShotDetector()
    gray = _frame(100)
    red = np.zeros((180, 320, 3), dtype=np.uint8)
    red[:, :, 2] = 200
    h = sd._hist(gray)
    d_same = cv2_compare(h, sd._hist(_frame(100)))
    d_far = cv2_compare(h, sd._hist(red))
    assert d_same == 0.0
    assert d_far > 0.5


def cv2_compare(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CHISQR))
