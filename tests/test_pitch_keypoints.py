"""PITCH_KP_WORLD / make_pitch_kp_world 关键点世界坐标表正确性测试。

表遵循 Roboflow 的 SoccerPitchConfiguration.vertices 顺序（roboflow/sports），
按 FIFA 105×68 米球场适配。
"""

from __future__ import annotations

import numpy as np
import pytest

from football_log.vision.pitch_keypoint_detector import (
    PITCH_KP_WORLD,
    make_pitch_kp_world,
)


def test_table_has_32_finite_points():
    t = make_pitch_kp_world()
    assert t.shape == (32, 2)
    assert np.isfinite(t).all()


def test_default_constant_matches_generator():
    assert np.array_equal(PITCH_KP_WORLD, make_pitch_kp_world())


def test_corners_and_boundaries():
    t = make_pitch_kp_world()
    L, W = 105.0, 68.0
    assert t[0] == pytest.approx((0.0, 0.0))
    assert t[5] == pytest.approx((0.0, W))
    assert t[24] == pytest.approx((L, 0.0))
    assert t[29] == pytest.approx((L, W))
    assert t[13] == pytest.approx((L / 2, 0.0))   # 中线×近边线
    assert t[16] == pytest.approx((L / 2, W))      # 中线×远边线


def test_penalty_and_goal_areas_fifa_dimensions():
    t = make_pitch_kp_world()
    cy = 34.0
    assert t[9] == pytest.approx((16.5, cy - 20.16))    # 左禁区近边内角
    assert t[12] == pytest.approx((16.5, cy + 20.16))   # 左禁区远边内角
    assert t[6] == pytest.approx((5.5, cy - 9.16))      # 左球门区近边内角
    assert t[7] == pytest.approx((5.5, cy + 9.16))      # 左球门区远边内角
    assert t[8] == pytest.approx((11.0, cy))            # 左点球点
    assert t[21] == pytest.approx((105.0 - 11.0, cy))   # 右点球点
    assert t[30] == pytest.approx((52.5 - 9.15, cy))    # 中圈左
    assert t[31] == pytest.approx((52.5 + 9.15, cy))    # 中圈右


def test_left_right_mirror_symmetry():
    t = make_pitch_kp_world()
    L = 105.0
    pairs = [
        (0, 24), (1, 25), (2, 26), (3, 27), (4, 28), (5, 29),
        (6, 22), (7, 23), (8, 21), (9, 17), (10, 18), (11, 19), (12, 20),
    ]
    for li, ri in pairs:
        lx, ly = t[li]
        rx, ry = t[ri]
        assert rx == pytest.approx(L - lx)
        assert ry == pytest.approx(ly)


def test_top_bottom_mirror_symmetry():
    t = make_pitch_kp_world()
    cy = 34.0
    pairs = [
        (1, 4), (2, 3), (6, 7), (9, 12), (10, 11),
        (17, 20), (18, 19), (22, 23), (25, 28), (26, 27),
        (14, 15),
    ]
    for ni, fi in pairs:
        nx, ny = t[ni]
        fx, fy = t[fi]
        assert fx == pytest.approx(nx)
        assert fy == pytest.approx(2 * cy - ny)


def test_parameterised_dimensions_scale_center_keep_fifa_markings():
    t = make_pitch_kp_world(length_m=100.0, width_m=64.0)
    assert t[13] == pytest.approx((50.0, 0.0))     # 中线随长度缩放
    assert t[24] == pytest.approx((100.0, 0.0))
    assert t[5] == pytest.approx((0.0, 64.0))
    # 禁区深度/半宽保持 FIFA 固定值，围绕 width/2 居中
    assert t[9] == pytest.approx((16.5, 32.0 - 20.16))
