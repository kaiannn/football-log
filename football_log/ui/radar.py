"""BEV radar — matplotlib vector pitch + OpenCV markers with motion trails.

Rendering order (back → front):
  1. vector pitch (matplotlib, cached)
  2. player/referee motion trails (tapered "comet" tails)
  3. ball trail
  4. player markers (white ring + shadow) + ID badges
  5. ball marker + legend
"""

from __future__ import annotations

from collections import deque
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Circle, Arc

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

# Canvas dimensions (output image size)
_CANVAS_W = 1600
_CANVAS_H = 1067

# Pitch layout constants (normalised 0..1)
_PX0, _PY0 = 0.05, 0.04  # left/top margin
_PX1, _PY1 = 0.95, 0.88  # right/bottom of pitch area
_LEGEND_Y0 = 0.90  # legend band start

# Pitch geometry in metres
_PITCH_L = 105.0
_PITCH_W = 68.0
_PA_DEPTH = 16.5
_PA_HALF_W = 20.15
_GA_DEPTH = 5.5
_GA_HALF_W = 9.15
_CC_R = 9.15
_PS_X = 11.0
_CORNER_R = 1.0
_GOAL_DEPTH = 3.5
_GOAL_HALF_W = 3.66

# Colours
_C_GRASS_DARK = "#1d5f1d"
_C_GRASS_LIGHT = "#257425"
_C_LINE = "#e2e2e2"
_C_GOAL = "#b6b6b6"
_C_BORDER = "#0f3710"

# Marker colours (BGR)
_DOT_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Team A":  (70, 57, 230),   # vivid red
    "Team B":  (224, 128, 41),  # vivid blue
    "Ball":    (0, 210, 255),   # yellow
    "Referee": (0, 165, 255),   # orange
    "Player":  (150, 150, 150),
}
_DOT_R = 0.9   # metres, visual radius on pitch
_BALL_R = 0.55

# Motion trails
_TRAIL_LEN = 22          # frames of history per player
_BALL_TRAIL_LEN = 8
_TRAIL_CASING = (24, 24, 24)
_STALE_FRAMES = 40       # evict tracks not seen for this many frames


def _world_to_fig(wx: float, wy: float) -> Tuple[float, float]:
    """World metres → figure-normalised coordinates."""
    nx = np.clip(wx / _PITCH_L, 0.0, 1.0)
    ny = np.clip(wy / _PITCH_W, 0.0, 1.0)
    fx = _PX0 + nx * (_PX1 - _PX0)
    fy = _PY0 + ny * (_PY1 - _PY0)
    return fx, fy


def _dot_color(label: str) -> Tuple[int, int, int]:
    for key, col in _DOT_COLORS.items():
        if key in label:
            return col
    return _DOT_COLORS["Player"]


def _dim(color: Tuple[int, int, int], f: float) -> Tuple[int, int, int]:
    """Return a dimmed version of a BGR colour (for trail tails)."""
    return tuple(int(c * f) for c in color)


def _draw_pitch(ax: plt.Axes) -> None:
    """Draw pitch markings in world-metre coordinates on the axes."""
    ax.set_xlim(-_PITCH_L * 0.02, _PITCH_L * 1.02)
    ax.set_ylim(-_PITCH_W * 0.02, _PITCH_W * 1.02)
    ax.set_aspect("equal")
    ax.axis("off")

    pw, ph = _PITCH_L, _PITCH_W

    # Grass stripes
    n_stripes = 10
    sw = pw / n_stripes
    for i in range(n_stripes):
        c = _C_GRASS_LIGHT if i % 2 == 0 else _C_GRASS_DARK
        ax.add_patch(mpatches.Rectangle((i * sw, 0), sw, ph, fc=c, ec="none"))

    # Border
    ax.add_patch(mpatches.Rectangle((-1.5, -1.5), pw + 3, ph + 3, fc=_C_BORDER, ec="none", zorder=0))

    # Re-draw grass on top of border
    for i in range(n_stripes):
        c = _C_GRASS_LIGHT if i % 2 == 0 else _C_GRASS_DARK
        ax.add_patch(mpatches.Rectangle((i * sw, 0), sw, ph, fc=c, ec="none", zorder=1))

    lw = 1.2
    lc = _C_LINE

    # Outer boundary
    ax.add_patch(mpatches.Rectangle((0, 0), pw, ph, fc="none", ec=lc, lw=lw, zorder=5))

    # Halfway line
    ax.plot([pw / 2, pw / 2], [0, ph], color=lc, lw=lw, zorder=5)

    # Centre circle + dot
    ax.add_patch(Circle((pw / 2, ph / 2), _CC_R, fc="none", ec=lc, lw=lw, zorder=5))
    ax.plot(pw / 2, ph / 2, "o", color=lc, ms=2.5, zorder=5)

    # Penalty areas
    for sx in [0, pw - _PA_DEPTH]:
        ax.add_patch(mpatches.Rectangle((sx, ph / 2 - _PA_HALF_W), _PA_DEPTH, 2 * _PA_HALF_W,
                                        fc="none", ec=lc, lw=lw, zorder=5))

    # Goal areas
    for sx in [0, pw - _GA_DEPTH]:
        ax.add_patch(mpatches.Rectangle((sx, ph / 2 - _GA_HALF_W), _GA_DEPTH, 2 * _GA_HALF_W,
                                        fc="none", ec=lc, lw=lw, zorder=5))

    # Penalty arcs (only the arc outside the penalty area)
    for px in [_PS_X, pw - _PS_X]:
        ax.add_patch(Arc((px, ph / 2), 2 * _CC_R, 2 * _CC_R,
                         angle=0, theta1=-53, theta2=53,
                         color=lc, lw=lw, zorder=5))

    # Penalty spots
    for px in [_PS_X, pw - _PS_X]:
        ax.plot(px, ph / 2, "o", color=lc, ms=2.5, zorder=5)

    # Goals
    for gx, sign in [(0, -1), (pw, 1)]:
        x1 = gx
        x2 = gx + sign * _GOAL_DEPTH
        y1 = ph / 2 - _GOAL_HALF_W
        y2 = ph / 2 + _GOAL_HALF_W
        ax.add_patch(mpatches.Rectangle((min(x1, x2), y1), abs(x2 - x1), y2 - y1,
                                        fc="none", ec=_C_GOAL, lw=0.8, zorder=5))
        # Net grid
        for t in np.linspace(0, 1, 5)[1:-1]:
            yy = y1 + t * (y2 - y1)
            ax.plot([x1, x2], [yy, yy], color=_C_GOAL, lw=0.3, zorder=4)
        for t in np.linspace(0, 1, 4)[1:-1]:
            xx = x1 + t * (x2 - x1)
            ax.plot([xx, xx], [y1, y2], color=_C_GOAL, lw=0.3, zorder=4)

    # Corner arcs
    for cx, cy, a1 in [(0, 0, 0), (pw, 0, 90), (pw, ph, 180), (0, ph, 270)]:
        ax.add_patch(Arc((cx, cy), 2 * _CORNER_R, 2 * _CORNER_R,
                         angle=a1, theta1=0, theta2=90,
                         color=lc, lw=lw, zorder=5))


def _fig_to_bgr(fig: plt.Figure) -> np.ndarray:
    """Render a matplotlib figure to a BGR numpy array."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi, bbox_inches="tight", pad_inches=0.02,
                facecolor=_C_BORDER, edgecolor="none")
    buf.seek(0)
    img_array = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    buf.close()
    if img.shape[1] != _CANVAS_W or img.shape[0] != _CANVAS_H:
        img = cv2.resize(img, (_CANVAS_W, _CANVAS_H), interpolation=cv2.INTER_AREA)
    return img


class RadarRenderer:
    def __init__(self, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
        self.pitch_length_m = pitch_length_m
        self.pitch_width_m = pitch_width_m
        self._H_canvas: Optional[np.ndarray] = None
        self._blank: Optional[np.ndarray] = None
        self._pad_x = int(_PX0 * _CANVAS_W)
        self._pad_y = int(_PY0 * _CANVAS_H)
        self._pw = _CANVAS_W - 2 * self._pad_x
        self._ph = _CANVAS_H - 2 * self._pad_y

        # Motion-trail state
        self._trails: Dict[int, deque] = {}
        self._ball_trail: deque = deque(maxlen=_BALL_TRAIL_LEN)
        self._last_seen: Dict[int, int] = {}
        self._frame = 0

    def _get_blank(self) -> np.ndarray:
        if self._blank is None:
            fig, ax = plt.subplots(1, 1, figsize=(_CANVAS_W / 100, _CANVAS_H / 100), dpi=100)
            _draw_pitch(ax)
            self._blank = _fig_to_bgr(fig)
            plt.close(fig)
        return self._blank.copy()

    def reset(self) -> None:
        """Clear motion trails (call on shot cut so stale tracks don't streak)."""
        self._trails.clear()
        self._ball_trail.clear()
        self._last_seen.clear()

    def set_homography(self, H_pixel_to_world: np.ndarray) -> None:
        src = np.array([
            [0.0, 0.0],
            [self.pitch_length_m, 0.0],
            [self.pitch_length_m, self.pitch_width_m],
            [0.0, self.pitch_width_m],
        ], dtype=np.float32)
        dst = np.array([
            [self._pad_x, self._pad_y],
            [self._pad_x + self._pw, self._pad_y],
            [self._pad_x + self._pw, self._pad_y + self._ph],
            [self._pad_x, self._pad_y + self._ph],
        ], dtype=np.float32)
        H_w2c, _ = cv2.findHomography(src, dst)
        if H_w2c is not None:
            self._H_canvas = H_w2c @ H_pixel_to_world

    def _update_homography(self, quad: np.ndarray) -> None:
        src = quad.astype(np.float32).reshape(4, 2)
        dst = np.array([
            [self._pad_x, self._pad_y],
            [self._pad_x + self._pw, self._pad_y],
            [self._pad_x + self._pw, self._pad_y + self._ph],
            [self._pad_x, self._pad_y + self._ph],
        ], dtype=np.float32)
        self._H_canvas, _ = cv2.findHomography(src, dst)

    def _world_to_canvas(self, wx: float, wy: float) -> Tuple[int, int]:
        nx = float(np.clip(wx / self.pitch_length_m, 0.0, 1.0))
        ny = float(np.clip(wy / self.pitch_width_m, 0.0, 1.0))
        return int(self._pad_x + nx * self._pw), int(self._pad_y + ny * self._ph)

    def _pixel_to_canvas(self, foot_px: np.ndarray) -> Optional[Tuple[int, int]]:
        if self._H_canvas is None:
            return None
        pt = np.array([[[float(foot_px[0]), float(foot_px[1])]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._H_canvas)
        return int(out[0, 0, 0]), int(out[0, 0, 1])

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_trail(canvas: np.ndarray, pts: List[Tuple[int, int]],
                    color: Tuple[int, int, int], max_r: int) -> None:
        """Tapered comet tail: circles growing toward the head (last point)."""
        n = len(pts)
        if n < 2:
            return
        for i, (x, y) in enumerate(pts):
            f = (i + 1) / n
            r = max(1, int(max_r * f))
            cv2.circle(canvas, (x, y), r + 1, _TRAIL_CASING, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), r, color, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_marker(canvas: np.ndarray, rx: int, ry: int, r_px: int,
                     color: Tuple[int, int, int]) -> None:
        """Player marker: drop shadow + white ring + team fill."""
        cv2.circle(canvas, (rx + 2, ry + 2), r_px + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), r_px + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), r_px, color, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_ball(canvas: np.ndarray, rx: int, ry: int, r_px: int) -> None:
        """Ball marker: glow + dark ring + bright core."""
        cv2.circle(canvas, (rx, ry), r_px + 4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), r_px + 1, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), max(1, r_px - 1), (0, 235, 255), -1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def render(
        self,
        detections: List[Dict],
        *,
        field_quad_xy: Optional[np.ndarray] = None,
        frame_shape: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        canvas = self._get_blank()

        if field_quad_xy is not None and field_quad_xy.shape == (4, 2):
            self._update_homography(field_quad_xy)

        pad_x, pad_y, pw, ph = self._pad_x, self._pad_y, self._pw, self._ph
        px_per_m = pw / self.pitch_length_m
        self._frame += 1

        # --- resolve each detection to a canvas position first ---
        resolved = []  # (label, track_id, is_ball, rx, ry, color, r_px)
        for obj in detections:
            label = obj.get("label", "Player")
            color_bgr = _dot_color(label)
            is_ball = "Ball" in label

            wx = obj.get("world_x_m")
            wy = obj.get("world_y_m")
            if wx is not None and wy is not None:
                rx, ry = self._world_to_canvas(float(wx), float(wy))
            elif self._H_canvas is not None:
                bbox = obj.get("bbox")
                if bbox is None:
                    bbox = (int(obj["x"]), int(obj["y"]), int(obj["w"]), int(obj["h"]))
                x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                foot = np.array([x + w // 2, y + h], dtype=np.float32)
                pt = self._pixel_to_canvas(foot)
                if pt is None:
                    continue
                rx, ry = pt
            else:
                continue

            if not (pad_x - 20 <= rx <= pad_x + pw + 20 and pad_y - 20 <= ry <= pad_y + ph + 20):
                continue

            r = _BALL_R if is_ball else _DOT_R
            r_px = max(4, int(r * px_per_m))
            resolved.append((label, obj.get("track_id", obj.get("id", -1)),
                             is_ball, rx, ry, color_bgr, r_px))

        # --- update trail state ---
        seen_tracks = set()
        for label, tid, is_ball, rx, ry, color, r_px in resolved:
            if is_ball:
                self._ball_trail.append((rx, ry))
            else:
                tr = self._trails.setdefault(int(tid), deque(maxlen=_TRAIL_LEN))
                tr.append((rx, ry))
                self._last_seen[int(tid)] = self._frame
                seen_tracks.add(int(tid))

        # --- draw player trails (behind markers) ---
        for tid, pts in self._trails.items():
            color = self._track_color(tid, resolved)
            self._draw_trail(canvas, list(pts), _dim(color, 0.55), 6)

        # --- draw ball trail ---
        if len(self._ball_trail) >= 2:
            self._draw_trail(canvas, list(self._ball_trail), (0, 160, 255), 4)

        # --- draw markers ---
        for label, tid, is_ball, rx, ry, color, r_px in resolved:
            if is_ball:
                self._draw_ball(canvas, rx, ry, max(4, int(0.55 * px_per_m)))
            else:
                self._draw_marker(canvas, rx, ry, r_px, color)
                # ID badge
                tid_str = str(tid)
                font = cv2.FONT_HERSHEY_SIMPLEX
                fscale, fthick = 0.36, 1
                (tw, th), _ = cv2.getTextSize(tid_str, font, fscale, fthick)
                tx = rx - tw // 2
                ty = ry - r_px - 7
                cv2.rectangle(canvas, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3),
                              (20, 20, 20), -1, cv2.LINE_AA)
                cv2.putText(canvas, tid_str, (tx, ty), font, fscale,
                            (245, 245, 245), fthick, cv2.LINE_AA)

        # --- evict stale tracks ---
        for tid in list(self._trails.keys()):
            if self._frame - self._last_seen.get(tid, 0) > _STALE_FRAMES:
                del self._trails[tid]
                self._last_seen.pop(tid, None)

        # --- legend ---
        leg_y = int(_LEGEND_Y0 * _CANVAS_H) + 10
        entries = [("Team A", _DOT_COLORS["Team A"]), ("Team B", _DOT_COLORS["Team B"]),
                   ("Referee", _DOT_COLORS["Referee"]), ("Ball", _DOT_COLORS["Ball"])]
        lx = pad_x + 10
        font = cv2.FONT_HERSHEY_SIMPLEX
        for name, bgr in entries:
            cv2.circle(canvas, (lx + 7, leg_y + 4), 7, (0, 0, 0), -1)
            cv2.circle(canvas, (lx + 7, leg_y + 4), 6, bgr, -1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(name, font, 0.42, 1)
            cv2.putText(canvas, name, (lx + 18, leg_y + 8), font, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
            lx += tw + 38

        return canvas

    def _track_color(self, tid: int, resolved: List[Tuple]) -> Tuple[int, int, int]:
        """Colour a trail by the track's most recent label colour."""
        for label, t, is_ball, rx, ry, color, r_px in resolved:
            if t == tid and not is_ball:
                return color
        return _DOT_COLORS["Player"]
