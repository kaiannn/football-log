"""视频/摄像头读取 → 跟踪 → 可选世界坐标 → 导出。

Pipeline 支持通过 Protocol 注入自定义组件：
- detector:   protocols.Detector      (默认 YoloByteTrackTracker)
- team_cls:   protocols.TeamClassifierProto (默认 TeamClassifier)
- projector:  protocols.WorldProjector (默认 HomographyProjector / PinholeGroundProjector)
- pitch_est:  protocols.PitchEstimator (无默认实现，需自行注入)
- exporter:   protocols.Exporter       (默认 TrackingDataWriter)

使用方式：
    config = PipelineConfig(video_path="match.mp4", save_video=True)
    pipeline = VideoTrackerPipeline(config)
    pipeline.run()

    # 或注入自定义组件：
    pipeline = VideoTrackerPipeline(config, detector=MyDetector())
"""

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from football_log.config import DEFAULT_BALL_MODEL, DEFAULT_PITCH_KP_MODEL, DEFAULT_TRACKER
from football_log.io.export import TrackingDataWriter
from football_log.pitch.observation import PitchObservation
from football_log.protocols import Detection
from football_log.ui.overlay import draw_frame_hud, draw_tracking_overlay
from football_log.ui.radar import RadarRenderer
from football_log.vision.team_classifier import TeamClassifier
from football_log.vision.team_classifier_keypoint import KeypointTeamClassifier
from football_log.vision.tracker import YoloByteTrackTracker
from football_log.vision.shot_detector import ShotDetector
from football_log.world.auto_calibration import (
    AutoCalibrationProjector,
    HomographySequenceSource,
    HomographySmoother,
    KeyframeOpticalFlowSource,
    load_keyframes_json,
)
from football_log.world.homography import Homography, HomographyProjector
from football_log.world.pitch_model import PitchSpec
from football_log.world.pinhole_ground import PinholeGroundProjector, load_pinhole_ground_projector
from football_log.world.track_filter import TrackFilter, jump_likelihood_from_height_change

if TYPE_CHECKING:
    from football_log.protocols import (
        Detector,
        Exporter,
        PitchEstimator,
        TeamClassifierProto,
        WorldProjector,
    )


def _parse_video_source(source: str):
    if source.startswith("cam"):
        parts = source.split(":")
        device_id = int(parts[1]) if len(parts) > 1 else 0
        return device_id, True
    return source, False


def _load_homography(path: Optional[str]) -> Optional[Homography]:
    if not path or not os.path.isfile(path):
        return None
    arr = np.load(path)
    if arr.shape != (3, 3):
        raise ValueError(f"Homography must be 3x3, got {arr.shape}")
    return Homography(arr)


def _enrich_detections(
    detections: List[Detection],
    projector: Optional["WorldProjector"],
) -> List[Detection]:
    if projector is None:
        return detections
    for det in detections:
        wx, wy = projector.project(det.bbox, det.label)
        det.world_x_m = wx
        det.world_y_m = wy
    return detections


@dataclass
class PipelineConfig:
    """流水线配置 — 所有非插件参数。

    传递给 VideoTrackerPipeline(config) 即可运行。
    """

    video_path: str
    output_dir: str = "outputs"
    output_format: str = "both"
    model_name: str = "yolov8n.pt"
    conf: float = 0.3
    imgsz: int = 640
    detect_every_n: int = 1
    show_ui: bool = True
    tracker: str = DEFAULT_TRACKER
    homography_path: Optional[str] = None
    camera_calib_path: Optional[str] = None
    auto_calibration_keyframes: Optional[str] = None
    homography_sequence_path: Optional[str] = None
    homography_smoothing_alpha: float = 0.3
    pitch: Optional[PitchSpec] = None
    keypoint_every_n: int = 15
    team_colors: Optional[List[tuple]] = None
    team_classifier_kind: str = "hsv"
    player_class_ids: Optional[List[int]] = None
    ball_class_ids: Optional[List[int]] = None
    referee_class_ids: Optional[List[int]] = None
    bev_smoothing: bool = False
    team_class_model: Optional[str] = None
    save_video: bool = False
    save_radar: bool = False
    pitch_keypoint_model: Optional[str] = DEFAULT_PITCH_KP_MODEL
    ball_model: Optional[str] = DEFAULT_BALL_MODEL
    ball_slicer: bool = False


class VideoTrackerPipeline:
    """核心流水线。

    使用方式一（推荐）：
        config = PipelineConfig(video_path="match.mp4", save_video=True)
        pipeline = VideoTrackerPipeline(config)

    使用方式二（注入自定义组件）：
        config = PipelineConfig(video_path="match.mp4")
        pipeline = VideoTrackerPipeline(config, detector=MyCustomDetector())
    """

    def __init__(
        self,
        config: PipelineConfig,
        # ------ 插件注入点 ------
        detector: Optional["Detector"] = None,
        team_cls: Optional["TeamClassifierProto"] = None,
        projector: Optional["WorldProjector"] = None,
        pitch_est: Optional["PitchEstimator"] = None,
        exporter: Optional["Exporter"] = None,
    ):
        cfg = config
        self.video_path = cfg.video_path
        source, self.is_camera = _parse_video_source(cfg.video_path)
        # Defer VideoCapture open until after all model loading — on macOS/AVFoundation
        # the file handle can be dropped while PyTorch/Metal initialises CUDA/MPS.
        self._video_source = source

        # Probe FPS before models load (file stays closed after probe).
        _probe = cv2.VideoCapture(source)
        if not _probe.isOpened():
            kind = "摄像头" if self.is_camera else "视频文件"
            raise SystemExit(f"无法打开{kind}: {cfg.video_path}")
        if self.is_camera:
            self.fps = _probe.get(cv2.CAP_PROP_FPS)
            if not self.fps or self.fps <= 0:
                self.fps = 30.0
        else:
            self.fps = _probe.get(cv2.CAP_PROP_FPS) or 25
        _probe.release()
        self.delay = int(1000 / self.fps)
        self.show_ui = cfg.show_ui
        self.detect_every_n = max(1, cfg.detect_every_n)
        self.frame_idx = 0
        self._stop_requested = False

        # ------ 组件初始化（注入优先，否则创建默认） ------

        if team_cls is not None:
            self.team_classifier: "TeamClassifierProto" = team_cls
        elif cfg.team_classifier_kind == "keypoint":
            self.team_classifier = KeypointTeamClassifier(team_colors=cfg.team_colors)
        else:
            self.team_classifier = TeamClassifier(team_colors=cfg.team_colors)

        if detector is not None:
            self._detector: "Detector" = detector
        elif cfg.team_class_model:
            yolo = YoloByteTrackTracker(
                model_name=cfg.team_class_model,
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                tracker=cfg.tracker,
                player_class_ids=(),
                ball_class_ids=(5,),
                referee_class_ids=(4,),
                team_a_class_ids=(0, 2),
                team_b_class_ids=(1, 3),
            )
            self._detector = yolo
        elif cfg.tracker.strip().lower() == "deepsort":
            from football_log.vision.deepsort_tracker import DeepSortTracker
            ds = DeepSortTracker(
                model_name=cfg.model_name,
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                player_class_ids=tuple(cfg.player_class_ids) if cfg.player_class_ids else (0,),
                ball_class_ids=tuple(cfg.ball_class_ids) if cfg.ball_class_ids else (32,),
                referee_class_ids=tuple(cfg.referee_class_ids) if cfg.referee_class_ids else None,
            )
            ds.set_team_classifier(self.team_classifier)
            self._detector = ds
        else:
            yolo = YoloByteTrackTracker(
                model_name=cfg.model_name,
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                tracker=cfg.tracker,
                player_class_ids=tuple(cfg.player_class_ids) if cfg.player_class_ids else (0,),
                ball_class_ids=tuple(cfg.ball_class_ids) if cfg.ball_class_ids else (32,),
                referee_class_ids=tuple(cfg.referee_class_ids) if cfg.referee_class_ids else None,
            )
            yolo.set_team_classifier(self.team_classifier)
            self._detector = yolo

        if projector is not None:
            self._projector: Optional["WorldProjector"] = projector
        else:
            _pinhole: Optional[PinholeGroundProjector] = None
            if cfg.camera_calib_path:
                _pinhole = load_pinhole_ground_projector(cfg.camera_calib_path)
            _H = _load_homography(cfg.homography_path)
            _auto: Optional[AutoCalibrationProjector] = None
            if cfg.auto_calibration_keyframes:
                kfs = load_keyframes_json(Path(cfg.auto_calibration_keyframes))
                _source = KeyframeOpticalFlowSource(kfs)
                _smoother = HomographySmoother(alpha=cfg.homography_smoothing_alpha)
                _auto = AutoCalibrationProjector(_source, _smoother)
            elif cfg.homography_sequence_path:
                _source = HomographySequenceSource(Path(cfg.homography_sequence_path))
                _smoother = HomographySmoother(alpha=cfg.homography_smoothing_alpha)
                _auto = AutoCalibrationProjector(_source, _smoother)

            if _auto is not None:
                self._projector = _auto
            elif _pinhole is not None:
                self._projector = _pinhole
            elif _H is not None:
                self._projector = HomographyProjector(_H)
            else:
                self._projector = None
        self.pitch = cfg.pitch or PitchSpec()

        self._pitch_estimator: Optional["PitchEstimator"] = pitch_est
        self._last_pitch_obs: Optional[PitchObservation] = None
        self._keypoint_every_n = max(1, int(cfg.keypoint_every_n))

        # BEV Kalman smoothing — useful with any world-coordinate source:
        # an explicit projector OR the pitch-keypoint model (per-frame H).
        world_on = self._projector is not None or bool(cfg.pitch_keypoint_model)
        self.bev_smoothing = bool(cfg.bev_smoothing) and world_on
        self._track_filter: Optional[TrackFilter] = (
            TrackFilter(fps=self.fps) if self.bev_smoothing else None
        )
        self._prev_bbox_heights: Dict[int, float] = {}
        self._ground_anchors: Dict[int, deque] = {}

        if self.is_camera:
            stem = f"cam_{time.strftime('%Y%m%d_%H%M%S')}"
        else:
            stem = os.path.splitext(os.path.basename(self.video_path))[0]

        extra_meta = {
            "pitch_length_m": self.pitch.length_m,
            "pitch_width_m": self.pitch.width_m,
            "homography_path": cfg.homography_path,
            "camera_calib_path": cfg.camera_calib_path,
            "auto_calibration_keyframes": cfg.auto_calibration_keyframes,
            "homography_sequence_path": cfg.homography_sequence_path,
            "pitch_keypoint_model": cfg.pitch_keypoint_model,
            "world_coords_enabled": world_on,
            "auto_calibration_enabled": hasattr(self._projector, "prepare_for_frame"),
            "player_class_ids": list(cfg.player_class_ids) if cfg.player_class_ids else [0],
            "ball_class_ids": list(cfg.ball_class_ids) if cfg.ball_class_ids else [32],
            "referee_class_ids": list(cfg.referee_class_ids) if cfg.referee_class_ids else [],
            "team_classifier_kind": cfg.team_classifier_kind if team_cls is None else "custom",
            "bev_smoothing_enabled": self.bev_smoothing,
        }

        if exporter is not None:
            self.data_writer: "Exporter" = exporter
        else:
            self.data_writer = TrackingDataWriter(
                output_dir=cfg.output_dir,
                output_prefix=f"{stem}_tracks",
                output_format=cfg.output_format,
                fps=self.fps,
                video_path=self.video_path,
                extra_meta=extra_meta,
            )

        self.last_tracked_detections: List[Detection] = []
        self._save_video = cfg.save_video
        self._save_radar = cfg.save_radar
        self._output_dir = cfg.output_dir
        self._stem = stem
        self._video_writer: Optional[cv2.VideoWriter] = None
        self._radar_renderer: Optional[RadarRenderer] = None
        self._radar_writer: Optional[cv2.VideoWriter] = None

        # Pitch keypoint detector
        self._pitch_kp_detector = None
        if cfg.pitch_keypoint_model:
            from football_log.vision.pitch_keypoint_detector import PitchKeypointDetector
            self._pitch_kp_detector = PitchKeypointDetector(
                cfg.pitch_keypoint_model,
                imgsz=cfg.imgsz,
                length_m=self.pitch.length_m,
                width_m=self.pitch.width_m,
            )
            logger.info("Pitch keypoint model → %s", cfg.pitch_keypoint_model)

        # Dedicated ball detector
        self._ball_detector = None
        if cfg.ball_model:
            from football_log.vision.ball_detector import BallDetector
            self._ball_detector = BallDetector(cfg.ball_model, conf=cfg.conf, imgsz=cfg.imgsz, slicer=cfg.ball_slicer)
            logger.info("Ball detection model → %s%s", cfg.ball_model, " (slicer)" if cfg.ball_slicer else "")

        # 镜头切换检测（约 1ms/帧）——切镜时重置跟踪器并丢弃过期单应，
        # 避免不同镜头之间互相污染。
        self._shot_detector = ShotDetector()
        self._shot_id = 0

        # Shared H from the pitch keypoint model (per-frame, no matrix EMA —
        # see iter_frames). Held until a new valid H replaces it or it goes stale.
        self._kp_H: Optional[np.ndarray] = None
        self._kp_H_misses = 0
        self._last_kp_frame = -self._keypoint_every_n
        self._stop_requested = False

        # Per-component timing accumulators (seconds).
        self._timing: Dict[str, float] = {
            "detect": 0.0, "keypoint": 0.0,
            "ball_detect": 0.0, "project": 0.0, "kalman": 0.0,
            "export": 0.0, "overlay": 0.0, "radar": 0.0,
        }

        # Open VideoCapture LAST — after all model init — to avoid AVFoundation
        # dropping the file handle during PyTorch/MPS/Metal initialisation on macOS.
        self.cap = cv2.VideoCapture(self._video_source, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            kind = "摄像头" if self.is_camera else "视频文件"
            raise SystemExit(f"无法打开{kind}: {video_path}")

        # Open video writers NOW that we have cap dimensions.
        if self._save_video:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_path = str(Path(self._output_dir) / f"{self._stem}_overlay.mp4")
            self._video_writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            logger.info("Recording overlay video → %s", out_path)

        if self._save_radar:
            from football_log.ui.radar import _CANVAS_W, _CANVAS_H
            radar_path = str(Path(self._output_dir) / f"{self._stem}_radar.mp4")
            self._radar_renderer = RadarRenderer(
                pitch_length_m=self.pitch.length_m,
                pitch_width_m=self.pitch.width_m,
            )
            self._radar_writer = cv2.VideoWriter(
                radar_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (_CANVAS_W, _CANVAS_H)
            )
            logger.info("Recording radar video → %s", radar_path)

    def run(self) -> None:
        det = self._detector
        model_info = "custom"
        if hasattr(det, "model"):
            m = det.model
            model_info = str(getattr(m, "ckpt_path", None) or getattr(m, "model_name", "yolo"))
        mode = "camera" if self.is_camera else "file"
        logger.info("Track pipeline (%s): model=%s, detect_every_n=%d", mode, model_info, self.detect_every_n)
        logger.info(
            "Output dir: %s, world coords: %s",
            getattr(self.data_writer, 'output_dir', '?'),
            self._projector is not None,
        )

        for frame, display, current, frame_idx in self.iter_frames():
            if self.show_ui:
                cv2.imshow("Video Tracker", display)
                key = cv2.waitKey(1 if self.is_camera else self.delay) & 0xFF
                if key == ord("q"):
                    break

        self.finish()

    def request_stop(self) -> None:
        """Request graceful stop of the processing loop."""
        self._stop_requested = True

    def iter_frames(self):
        _t = time.perf_counter
        while not self._stop_requested:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 镜头切换检测：切镜时重置跟踪器与标定，避免跨镜头复用旧状态。
            if self._shot_detector.update(frame):
                self._shot_id += 1
                logger.info("镜头切换 → shot %d @ frame %d", self._shot_id, self.frame_idx)
                reset = getattr(self._detector, "reset", None)
                if reset is not None:
                    reset()
                self._kp_H = None
                self._kp_H_misses = 0
                self.last_tracked_detections = []
                if self._radar_renderer is not None:
                    self._radar_renderer.reset()

            should_detect = (self.frame_idx % self.detect_every_n == 0) or not self.last_tracked_detections
            if should_detect:
                prepare = getattr(self.team_classifier, "update_pose_for_frame", None)
                if prepare is not None:
                    prepare(frame, self.frame_idx)
                _t0 = _t()
                self.last_tracked_detections = self._detector.detect(frame)
                self._timing["detect"] += _t() - _t0

            # Auto-calibration
            calib_prepare = getattr(self._projector, "prepare_for_frame", None)
            if calib_prepare is not None:
                calib_prepare(self.frame_idx, frame)

            detections = list(self.last_tracked_detections)

            # Pitch keypoint model: produces a homography for world coords and radar.
            if self._pitch_kp_detector is not None and (
                self.frame_idx - self._last_kp_frame >= self._keypoint_every_n
            ):
                self._last_kp_frame = self.frame_idx
                _t0 = _t()
                H_new, _, _ = self._pitch_kp_detector.detect(frame)
                if H_new is not None:
                    # 直接用当前帧 H（不再对矩阵做 EMA——矩阵空间内的线性插值
                    # 在透视变换下不成立，会把两张合法 H 混成退化矩阵）。
                    # 位置抖动交给下游 BEV Kalman 处理。
                    self._kp_H = H_new
                    self._kp_H_misses = 0
                else:
                    # 连续失败则丢弃过期 H —— 镜头可能已切换或摇走。
                    self._kp_H_misses += 1
                    if self._kp_H_misses >= 3:
                        self._kp_H = None
                self._timing["keypoint"] += _t() - _t0

            # Dedicated ball detector
            if self._ball_detector is not None and should_detect:
                _t0 = _t()
                ball_dets = self._ball_detector.detect(frame)
                self._timing["ball_detect"] += _t() - _t0
                if ball_dets:
                    detections = [d for d in detections if "Ball" not in d.label]
                    detections.append(ball_dets[0])

            # Ground-anchor correction for jumping players: when bev_smoothing
            # detects a likely jump, adjust the bbox bottom to the track's
            # historical ground level before projection.
            jump_likelihoods: Dict[int, float] = {}
            if self._track_filter is not None and self.bev_smoothing:
                frame_h = frame.shape[0]
                for det in detections:
                    if "Ball" in det.label:
                        continue
                    _, _, _, bh = det.bbox
                    prev_h = self._prev_bbox_heights.get(det.track_id)
                    jl = jump_likelihood_from_height_change(
                        bbox_height=float(bh),
                        prev_height=prev_h,
                        bbox_y_top=float(det.bbox[1]),
                        frame_height=frame_h,
                    )
                    self._prev_bbox_heights[det.track_id] = float(bh)
                    jump_likelihoods[det.track_id] = jl
                    # Track ground anchor (recent bbox bottom values).
                    anchor = self._ground_anchors.setdefault(det.track_id, deque(maxlen=30))
                    foot_y = det.bbox[1] + det.bbox[3]
                    if jl < 0.3:
                        anchor.append(foot_y)
                    # On jump, shift bbox to ground level.
                    if jl >= 0.5 and len(anchor) >= 5:
                        ground_y = int(np.median(list(anchor)))
                        delta = ground_y - foot_y
                        if delta > 0:
                            det.bbox = (det.bbox[0], det.bbox[1] + delta, det.bbox[2], det.bbox[3] - delta)

            _t0 = _t()
            detections = _enrich_detections(detections, self._projector)
            # If no calibrated projector, use keypoint H for world coords.
            if self._projector is None and self._kp_H is not None:
                for det in detections:
                    foot = np.array([[[
                        float(det.bbox[0] + det.bbox[2] / 2),
                        float(det.bbox[1] + det.bbox[3]),
                    ]]], dtype=np.float32)
                    pt = cv2.perspectiveTransform(foot, self._kp_H)
                    det.world_x_m = float(pt[0, 0, 0])
                    det.world_y_m = float(pt[0, 0, 1])
            self._timing["project"] += _t() - _t0

            _t0 = _t()
            if self._track_filter is not None:
                for det in detections:
                    jl = jump_likelihoods.get(det.track_id, 0.0)

                    if det.world_x_m is None or det.world_y_m is None:
                        smoothed = self._track_filter.update(
                            track_id=det.track_id,
                            world_xy=None,
                            frame_idx=self.frame_idx,
                            conf=float(det.conf),
                            jump_likelihood=jl,
                        )
                    else:
                        smoothed = self._track_filter.update(
                            track_id=det.track_id,
                            world_xy=(det.world_x_m, det.world_y_m),
                            frame_idx=self.frame_idx,
                            conf=float(det.conf),
                            jump_likelihood=jl,
                        )
                    if smoothed is not None:
                        det.world_x_m_smoothed = smoothed[0]
                        det.world_y_m_smoothed = smoothed[1]
                # Periodic eviction so the filter doesn't grow unbounded.
                if self.frame_idx % 300 == 0:
                    self._track_filter.evict_stale(self.frame_idx)
            self._timing["kalman"] += _t() - _t0

            _t0 = _t()
            for det in detections:
                det.extra["shot_id"] = self._shot_id
            self.data_writer.write_frame(self.frame_idx, detections)
            self._timing["export"] += _t() - _t0

            current_dicts = [d.to_dict() for d in detections]
            display = frame.copy()
            _t0 = _t()
            draw_tracking_overlay(display, current_dicts)
            draw_frame_hud(display, self.frame_idx, self.detect_every_n)
            if self._video_writer is not None:
                self._video_writer.write(display)
            self._timing["overlay"] += _t() - _t0

            if self._radar_renderer is not None and self._radar_writer is not None:
                _t0 = _t()
                if self._kp_H is not None:
                    self._radar_renderer.set_homography(self._kp_H)
                radar_img = self._radar_renderer.render(
                    current_dicts, frame_shape=frame.shape
                )
                self._radar_writer.write(radar_img)
                self._timing["radar"] += _t() - _t0

            yield frame, display, current_dicts, self.frame_idx
            self.frame_idx += 1

    def finish(self) -> None:
        self.cap.release()
        if self._video_writer is not None:
            self._video_writer.release()
        if self._radar_writer is not None:
            self._radar_writer.release()
        self.data_writer.close()
        if self.show_ui:
            cv2.destroyAllWindows()
        logger.info("轨迹导出完成，记录数: %d", self.data_writer.records_written)
        self._log_timing()

    def _log_timing(self) -> None:
        total = sum(self._timing.values())
        if total <= 0 or self.frame_idx == 0:
            return
        lines = [f"\n{'─' * 50}"]
        lines.append(f"  性能分析 ({self.frame_idx} 帧, 总耗时 {total:.1f}s, {self.frame_idx / total:.1f} FPS)")
        lines.append(f"{'─' * 50}")
        for name, t in sorted(self._timing.items(), key=lambda x: -x[1]):
            if t > 0:
                pct = t / total * 100
                avg_ms = t / self.frame_idx * 1000
                lines.append(f"  {name:<14} {t:6.1f}s  ({pct:4.1f}%)  avg {avg_ms:.1f}ms/帧")
        lines.append(f"{'─' * 50}")
        logger.info("\n".join(lines))
