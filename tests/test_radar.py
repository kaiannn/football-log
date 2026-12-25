"""雷达渲染器（ui/radar.py）冒烟测试：形状、轨迹累积、reset。"""

from __future__ import annotations

import numpy as np

from football_log.ui.radar import RadarRenderer


def _det(label: str, tid: int, wx: float, wy: float) -> dict:
    return {"label": label, "track_id": tid, "world_x_m": wx, "world_y_m": wy}


def test_render_shape_and_trails_accumulate():
    r = RadarRenderer()
    player = _det("Team A", 1, 20.0, 30.0)
    ball = _det("Ball", -1, 40.0, 32.0)

    for _ in range(5):
        player["world_x_m"] += 1.0
        ball["world_x_m"] += 1.5
        img = r.render([player, ball])

    assert img.shape == (1067, 1600, 3)
    assert 1 in r._trails, "球员轨迹未累积"
    assert len(r._trails[1]) == 5
    assert len(r._ball_trail) == 5


def test_reset_clears_trails():
    r = RadarRenderer()
    for _ in range(3):
        r.render([_det("Team B", 7, 50.0, 20.0)])
    assert 7 in r._trails

    r.reset()
    assert r._trails == {}
    assert len(r._ball_trail) == 0


def test_extreme_world_coords_clamped_to_pitch():
    r = RadarRenderer()
    r.render([_det("Team A", 99, 99999.0, -99999.0)])
    rx, ry = r._trails[99][-1]
    # 越界世界坐标被裁剪到球场范围内，不会产生越界像素
    assert r._pad_x - 20 <= rx <= r._pad_x + r._pw + 20
    assert r._pad_y - 20 <= ry <= r._pad_y + r._ph + 20
