"""流水线端到端测试：视频 → 结构化轨迹输出。

这里补上「单元测试永远拦不住真实视频 bug」的缺口——用确定性 stub 检测器
驱动真实 runner 循环（视频读取 → 镜头切换检测 → 世界坐标投影 → BEV 卡尔曼
→ JSONL 导出），断言输出的世界坐标落在球场内、shot_id 正确分段、平滑列存在。

第二个测试是可选的「黄金回归」：在真实视频 + 真实关键点模型都存在时，
断言世界坐标不出现极端离群（这正是此前 PITCH_KP_WORLD 表错位 bug 只在
真实视频上暴露、单测全绿却没拦住的原因）。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from football_log.app.runner import PipelineConfig, VideoTrackerPipeline
from football_log.protocols import Detection


# ---------------------------------------------------------------------------
# 确定性 stub 检测器：每帧返回固定目标，不加载任何模型。
# ---------------------------------------------------------------------------
class _StubDetector:
    def __init__(self) -> None:
        self.n_calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.n_calls += 1
        return [
            Detection(track_id=1, bbox=(60, 60, 30, 90), label="Team A", conf=0.9),
            Detection(track_id=2, bbox=(200, 40, 30, 90), label="Team B", conf=0.9),
            Detection(track_id=-1, bbox=(150, 80, 10, 10), label="Ball", conf=0.7),
        ]


def _make_synthetic_video(path: Path, n_frames: int = 30, size=(320, 180)) -> None:
    """前一半绿场、后一半红色画面，制造一次可被 ShotDetector 捕获的硬切。"""
    green = np.full((size[1], size[0], 3), (0, 180, 0), dtype=np.uint8)   # BGR 绿
    red = np.full((size[1], size[0], 3), (0, 0, 180), dtype=np.uint8)     # BGR 红
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size
    )
    assert writer.isOpened(), "无法创建测试视频"
    for i in range(n_frames):
        writer.write(green if i < n_frames // 2 else red)
    writer.release()


def _make_homography(path: Path, size=(320, 180)) -> None:
    """把整帧线性映射到 105×68 米球场：world = (x/320*105, y/180*68)。"""
    w, h = size
    H = np.array(
        [[105.0 / w, 0.0, 0.0], [0.0, 68.0 / h, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    np.save(path, H)


def test_pipeline_end_to_end_world_coords_and_shots(tmp_path: Path) -> None:
    video = tmp_path / "synthetic.mp4"
    H_path = tmp_path / "H.npy"
    _make_synthetic_video(video)
    _make_homography(H_path)

    cfg = PipelineConfig(
        video_path=str(video),
        output_dir=str(tmp_path / "out"),
        output_format="both",
        show_ui=False,
        homography_path=str(H_path),
        bev_smoothing=True,
        # 显式禁用关键点/球模型，测试不依赖任何权重文件。
        pitch_keypoint_model="",
        ball_model="",
    )
    pipeline = VideoTrackerPipeline(cfg, detector=_StubDetector())
    pipeline.run()

    jsonl = tmp_path / "out" / "synthetic_tracks.jsonl"
    assert jsonl.exists(), "未生成 JSONL 输出"

    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows, "输出为空"

    # 1) 完整 schema：世界坐标 + shot_id + 平滑列字段必须存在
    for r in rows:
        for field in ("frame_idx", "shot_id", "track_id", "label", "x", "y", "w", "h",
                      "conf", "world_x_m", "world_y_m", "world_x_m_smoothed",
                      "world_y_m_smoothed"):
            assert field in r, f"缺少字段 {field}"

    # 2) 世界坐标落在球场 [0,105]×[0,68] 内（stub 检测器 + 线性单应应精确落界）
    for r in rows:
        assert 0.0 <= r["world_x_m"] <= 105.0, f"world_x_m 越界: {r['world_x_m']}"
        assert 0.0 <= r["world_y_m"] <= 68.0, f"world_y_m 越界: {r['world_y_m']}"

    # 3) BEV 卡尔曼平滑列已产出（TrackFilter 从首帧即返回观测）
    assert any(r["world_x_m_smoothed"] is not None for r in rows), \
        "bev_smoothing 未产出平滑坐标"

    # 4) 镜头切换检测：视频两段颜色差异巨大，应至少切到 shot 1
    shot_ids = {r["shot_id"] for r in rows}
    assert max(shot_ids) >= 1, f"未检测到镜头切换，shot_id={shot_ids}"

    # 5) stub 检测器每帧都被调用（真实走完整循环，而非空跑）
    assert pipeline._detector.n_calls == 30


def _real_video_paths():
    """返回 (video, pitch_model, ball_model)，任一缺失则跳过真实视频黄金回归。"""
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "test_videos" / "manutd_30s.mp4",
        root / "test_videos" / "brighton_v_liverpool.mp4",
    ]
    video = next((p for p in candidates if p.is_file()), None)
    pitch = root / "runs" / "roboflow" / "football-pitch-detection.pt"
    ball = root / "runs" / "roboflow" / "football-ball-detection.pt"
    return video, pitch, ball


@pytest.mark.skipif(
    not all(_real_video_paths()),
    reason="需要真实视频（test_videos/*.mp4）与 Roboflow 模型（runs/roboflow/*.pt）",
)
def test_real_video_world_coords_within_pitch(tmp_path: Path) -> None:
    """黄金回归：真实视频 + 关键点模型的世界坐标不应出现极端离群。"""
    from football_log.vision.pitch_keypoint_detector import PITCH_KP_WORLD

    video, pitch, ball = _real_video_paths()
    L = float(PITCH_KP_WORLD[:, 0].max())
    W = float(PITCH_KP_WORLD[:, 1].max())

    cfg = PipelineConfig(
        video_path=str(video),
        output_dir=str(tmp_path / "out"),
        output_format="jsonl",
        show_ui=False,
        pitch_keypoint_model=str(pitch),
        ball_model=str(ball),
    )
    pipeline = VideoTrackerPipeline(cfg)
    pipeline.run()

    jsonl = tmp_path / "out" / f"{Path(video).stem}_tracks.jsonl"
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows

    world = [(r["world_x_m"], r["world_y_m"]) for r in rows
             if r["world_x_m"] is not None and r["world_y_m"] is not None]
    assert world, "未产出任何世界坐标"

    # 4× 球场尺寸容差（摄像机可拍到球场外区域）；极端离群（±数千米）必须为 0。
    margin = 4.0
    outliers = [(x, y) for x, y in world
                if abs(x) > margin * L or abs(y) > margin * W]
    assert not outliers, f"出现 {len(outliers)} 个极端离群世界坐标，示例: {outliers[:5]}"
