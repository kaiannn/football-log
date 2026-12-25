<div align="center">

# ⚽ football-log

**Video in, data out — turn football match video into analyzable structured trajectories**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/kaiannn/football-log/ci.yml?style=flat-square&label=CI)](https://github.com/kaiannn/football-log/actions)
[![Tests](https://img.shields.io/badge/tests-225-2EA44F?style=flat-square)](#testing)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

**English** · [中文](README.md)

[Quick Start](#quick-start) · [How it works](#how-it-works) · [Usage](#usage) · [Research modules](#research-modules) · [Plugin system](#plugin-system)

</div>

---

## What it does

Give it a football match video and it outputs, for every player / ball / referee in every frame,
**position, team label, tracking ID, world coordinates, and shot ID (`shot_id`)**.
The format is standard JSONL/CSV — keep analyzing with Pandas, DuckDB, or any BI tool.

![demo](assets/demo.gif)

*Left: annotated overlay · Right: radar (bird's-eye) view*

```
Input:  match.mp4
Output: match_tracks.jsonl

{"frame_idx": 120, "shot_id": 3, "timestamp_sec": 4.0, "track_id": 7, "label": "Team A", "x": 830, "y": 420, "w": 45, "h": 90, "conf": 0.87, "world_x_m": 34.2, "world_y_m": 51.8}
{"frame_idx": 120, "shot_id": 3, "timestamp_sec": 4.0, "track_id": 12, "label": "Team B", "x": 1200, "y": 380, "w": 42, "h": 88, "conf": 0.85, "world_x_m": 71.5, "world_y_m": 22.1}
{"frame_idx": 120, "shot_id": 3, "timestamp_sec": 4.0, "track_id": -1, "label": "Ball", "x": 955, "y": 410, "w": 12, "h": 12, "conf": 0.62, "world_x_m": 52.4, "world_y_m": 34.0}
...
```

With that data you can build heatmaps, distance covered, formation changes, sprint analysis,
match-event detection — whatever you need.

---

## How it works

The pipeline runs six steps, frame by frame:

```
┌───────────────────────────────────────────────────────────────────┐
│ ① Read frame                                                      │
│   cv2.VideoCapture decodes the video frame by frame               │
└─────────────────────────────┬─────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────────┐
│ ② Detect + track (every N frames; results reused in between)      │
│                                                                   │
│   ByteTrack (default)  → fastest                                  │
│   DeepSORT             → appearance embedding, more stable IDs    │
│                          under occlusion, 2-3x slower             │
│   6-class model        → outputs Team A/B/referee/ball directly,  │
│                          skips color clustering                   │
└─────────────────────────────┬─────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────────┐
│ ③ Team assignment — which team each player belongs to             │
│                                                                   │
│   HSV K-Means (default) → jersey color features, auto clustering  │
│                           + temporal voting                       │
│   Keypoint + LAB        → torso from pose keypoints + LAB voting  │
│   6-class model         → detector emits team labels, skip here   │
└─────────────────────────────┬─────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────────┐
│ ④ World-coordinate projection — pixel → meters on the pitch      │
│                                                                   │
│   Needs a "calibration" mapping pixels to the pitch:              │
│   • hand-annotated keyframes + optical-flow → moving cameras     │
│   • pitch keypoint model (32 pts)          → fully automatic ★    │
│   • static homography file                 → fixed camera         │
│   • pinhole camera calibration             → highest accuracy      │
│                                                                   │
│   + jump correction: anchor airborne players to ground level      │
└─────────────────────────────┬─────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────────┐
│ ⑤ BEV Kalman smoothing (optional)                                 │
│                                                                   │
│   Constant-velocity Kalman in world meters, dampens per-frame     │
│   projection noise; Mahalanobis gating rejects outliers           │
└─────────────────────────────┬─────────────────────────────────────┘
                              ↓
┌───────────────────────────────────────────────────────────────────┐
│ ⑥ Export                                                          │
│                                                                   │
│   JSONL/CSV tracks + meta.json                                    │
│   optional: annotated overlay video + radar view                  │
└───────────────────────────────────────────────────────────────────┘
```

**Shot-cut detection** is built into step ①: it compares adjacent-frame HSV histograms
to find hard cuts, resets the tracker and calibration on each cut, drops the stale
homography from the previous shot, and tags the output by `shot_id`.

### Input requirements

| Dimension | Best | Usable | Not recommended |
|-----------|------|--------|-----------------|
| Format | MP4 (H.264) | AVI, MOV | MKV, WebM |
| Resolution | 1920×1080 | 1280×720 | <720p, 4K |
| Frame rate | 25/30 fps | 50/60 fps | <20 fps |
| Camera | broadcast half-pitch, high angle | full-pitch tactical | close-up / goal-line / aerial |
| Content | normal match action | night matches | replays / slow-mo / overlaid captions |
| Calibration | keypoint model (auto) | hand-annotated keyframes | none |

**Worst case**: low resolution (<720p) + close-ups + no calibration + mixed-in replays —
low detection, fragmented tracks, world coordinates unusable.

---

## Quick Start

### Install

```bash
git clone https://github.com/kaiannn/football-log.git
cd football-log
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[deepsort,dev]"
```

### Download model weights

```bash
./scripts/download_models.sh
```

- Fine-tuned Module 1/3B weights: from GitHub Releases (MIT), no key needed.
- Roboflow 32-pt keypoint / dedicated ball models: from Releases when available, otherwise
  the script guides you through the free Roboflow API-key fallback.
- Base detector `yolov8n.pt`: auto-downloaded on first run.

> License: the Roboflow keypoint & ball models are AGPL-3.0; the fine-tuned Module 1/3B
> weights are MIT.

### 30-second run (tracks only, no extra models)

```bash
# Web UI (recommended — open http://localhost:7860 in your browser)
python3 run_web.py

# or CLI batch (outputs bbox + track_id + label)
python3 run.py --video match.mp4 --no-ui --output-format both
```

Pixel tracks need only a video file; **world coordinates (meters) additionally require
the keypoint model** — see "World coordinates" below.

---

## Usage

### Common scenarios

<details>
<summary><b>Tracks only, no world coordinates</b></summary>

```bash
python3 run.py --video match.mp4 --no-ui --output-format both
```

Outputs bbox, label, track_id, and conf for every target in every frame. No calibration needed.

</details>

<details>
<summary><b>World coordinates (recommended: pitch keypoint model)</b></summary>

```bash
# Download the keypoint model first: ./scripts/download_models.sh
python3 run.py --video match.mp4 --no-ui \
    --pitch-keypoint-model runs/roboflow/football-pitch-detection.pt \
    --bev-smoothing
```

The model detects the pitch's 32 keypoints → RANSAC fits a homography → projects to world
coordinates → Kalman smoothing.

</details>

<details>
<summary><b>World coordinates (manual calibration)</b></summary>

```bash
# Option 1: homography matrix file
python3 run.py --video match.mp4 --no-ui --homography homography.npy

# Option 2: pinhole calibration file
python3 run.py --video match.mp4 --no-ui --camera-calib camera_calib.json

# Option 3: keyframe auto-calibration
python3 run.py --video match.mp4 --no-ui \
    --auto-calibration-keyframes keyframes.json
```

</details>

<details>
<summary><b>Heavy occlusion, need more stable IDs</b></summary>

```bash
pip install deep-sort-realtime
python3 run.py --video match.mp4 --no-ui --tracker deepsort
```

DeepSORT uses appearance embeddings for re-identification — fewer ID switches in aerial
duels, tackles, and dense defending.

</details>

<details>
<summary><b>Skip color clustering with the 6-class model</b></summary>

```bash
python3 run.py --video match.mp4 --no-ui \
    --team-class-model runs/module3b_v1/weights/best.pt
```

The model emits Team A / Team B / referee / ball directly — no K-Means color clustering.
> These are the author's fine-tuned weights, downloaded from GitHub Releases by
> `./scripts/download_models.sh`.

</details>

<details>
<summary><b>Preview the UI</b></summary>

```bash
python3 run.py --video match.mp4
```

Press `q` to quit.

</details>

### Performance tuning

| Situation | What to do |
|-----------|------------|
| Too slow | `--detect-every-n 2` or `3` — skipping frames speeds things up a lot |
| World-coordinate jitter | `--bev-smoothing`, or raise `--homography-smoothing-alpha` |
| Wrong team assignment | `--team-colors B,G,R;B,G,R` to set colors manually, or `--team-class-model` |
| Ball not detected | `--ball-model runs/roboflow/football-ball-detection.pt` (dedicated ball model) |

### CLI reference

<details>
<summary>Expand for all arguments</summary>

**Basic I/O**

| Argument | Default | Description |
|----------|---------|-------------|
| `--video` | required | Input video path |
| `--output-dir` | `outputs` | Output directory |
| `--output-format` | `both` | `jsonl` / `csv` / `both` |
| `--no-ui` | — | Headless batch mode |
| `--save-video` | off | Save annotated overlay video |
| `--save-radar` | off | Save radar (bird's-eye) video |

**Detection & tracking**

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `yolov8n.pt` | YOLO weights path |
| `--tracker` | `botsort+reid` | `bytetrack` / `botsort` / `botsort+reid` / `deepsort` / custom `.yaml` |
| `--conf` | `0.3` | Detection confidence threshold |
| `--imgsz` | `640` | Inference size (pixels) |
| `--detect-every-n` | `1` | Run detection every N frames |

**Class-ID mapping**

| Argument | Default | Description |
|----------|---------|-------------|
| `--player-class-id` | `0` | Player class ID |
| `--ball-class-id` | `32` | Ball class ID |
| `--referee-class-id` | none | Referee class ID |

**Team assignment**

| Argument | Default | Description |
|----------|---------|-------------|
| `--team-classifier` | `hsv` | `hsv` / `keypoint` |
| `--team-colors` | none | Manually set colors `B,G,R;B,G,R` |
| `--team-class-model` | none | 6-class YOLO weights path |

**World-coordinate calibration**

| Argument | Default | Description |
|----------|---------|-------------|
| `--auto-calibration-keyframes` | none | Keyframe JSON (highest priority) |
| `--homography-sequence` | none | Per-frame homography `.npy` |
| `--homography` | none | Fixed homography `.npy` |
| `--camera-calib` | none | Pinhole calibration JSON/YAML |
| `--pitch-keypoint-model` | none | Pitch keypoint model path |
| `--homography-smoothing-alpha` | `0.3` | EMA smoothing coefficient |

**BEV smoothing**

| Argument | Default | Description |
|----------|---------|-------------|
| `--bev-smoothing` | off | Enable BEV Kalman filter |

**Other**

| Argument | Default | Description |
|----------|---------|-------------|
| `--pitch-length-m` / `--pitch-width-m` | `105` / `68` | Pitch dimensions |
| `--ball-model` | none | Dedicated ball-detection model |
| `--ball-slicer` | off | InferenceSlicer tiled detection (more accurate, slower) |
| `--save-debug-overlay` | off | Overlay pitch-detection debug layer |

</details>

---

## Output format

By default it writes `outputs/<video_name>_tracks.jsonl|csv` plus `<video_name>_tracks.meta.json`.

```jsonl
{"frame_idx": 120, "shot_id": 3, "timestamp_sec": 4.0, "track_id": 3, "label": "Team A", "x": 342, "y": 188, "w": 48, "h": 112, "conf": 0.87, "world_x_m": 23.4, "world_y_m": 51.2}
```

| Field | Type | Description |
|-------|------|-------------|
| `frame_idx` | int | Frame number |
| `shot_id` | int | Shot segment ID (increments on a detected cut) |
| `timestamp_sec` | float | Timestamp (seconds) |
| `track_id` | int | Tracking ID (`-1` for the ball) |
| `label` | str | `Team A` / `Team B` / `Ball` / `Referee` / `Player` |
| `x, y, w, h` | int | Bounding box (pixels) |
| `conf` | float | Detection confidence |
| `world_x_m`, `world_y_m` | float? | World coordinates (meters), requires calibration |
| `world_x_m_smoothed`, `world_y_m_smoothed` | float? | Smoothed world coordinates, requires `--bev-smoothing` |

---

## Research modules

Five optional modules stacked on top of the base pipeline:

### Module 1 — dedicated detection weights

YOLOv8s fine-tuned on SoccerNet GSR-2025, with an added referee class:

| Class | mAP@50 |
|-------|--------|
| player | 0.978 |
| ball | 0.867 |
| referee | 0.993 |

```bash
python3 run.py --video match.mp4 \
    --model runs/module1_v1/weights/best.pt \
    --player-class-id 0 --ball-class-id 1 --referee-class-id 2
```

> These are the author's fine-tuned weights, downloaded from GitHub Releases by
> `./scripts/download_models.sh`.

### Module 2 — DeepSORT + Re-ID

Standalone DeepSORT, using appearance embeddings to fix skipped-frame Kalman issues:

```bash
pip install deep-sort-realtime
python3 run.py --video match.mp4 --tracker deepsort
```

### Module 3A — keypoint team assignment

Pose keypoints extract the torso region + LAB color voting, more robust than full-box
HSV clustering:

```bash
python3 run.py --video match.mp4 --team-classifier keypoint
```

### Module 3B — 6-class detection = team assignment

YOLOv8n emits team labels directly:

| Class | mAP@50 |
|-------|--------|
| team_a_player | 0.764 |
| team_b_player | 0.766 |
| goalkeeper_a | 0.784 |
| goalkeeper_b | 0.844 |
| referee | 0.946 |
| ball | 0.277 |

```bash
python3 run.py --video match.mp4 \
    --team-class-model runs/module3b_v1/weights/best.pt
```

### Module 4 — per-frame auto-calibration

Hand-annotated keyframes + Lucas-Kanade optical-flow propagation, for moving cameras:

```bash
python3 run.py --video match.mp4 \
    --auto-calibration-keyframes keyframes.json
```

### Module 5 — BEV Kalman smoothing

Constant-velocity Kalman filtering for world-coordinate jumps caused by jumps/occlusion:

```bash
python3 run.py --video match.mp4 \
    --homography homography.npy --bev-smoothing
```

---

## Plugin system

Seven Protocol interfaces; plug in custom components:

```python
from football_log.app.runner import VideoTrackerPipeline

pipeline = VideoTrackerPipeline(
    video_path="match.mp4",
    detector=MyDetector(),         # replace the detector
    team_cls=MyClassifier(),       # replace team assignment
    projector=MyProjector(),       # replace coordinate projection
    exporter=MyExporter(),         # replace the exporter
)
pipeline.run()
```

| Protocol | Default implementation | Swap-in scenario |
|----------|------------------------|------------------|
| `Detector` | YOLO + ByteTrack | RT-DETR, DINO, custom detector |
| `TeamClassifierProto` | HSV K-Means | Re-ID, jersey-number recognition |
| `PitchEstimator` | — (no default) | learned pitch segmentation |
| `WorldProjector` | Homography / pinhole | TVCalib, etc. |
| `BallDetectorProto` | Roboflow ball model | dedicated small-object model |
| `PitchCalibratorProto` | 32-pt keypoint model | TVCalib, SoccerNet calibration |
| `Exporter` | JSONL/CSV | database, real-time API |

---

## Project structure

```
football_log/
├── app/
│   ├── runner.py              # core pipeline VideoTrackerPipeline
│   ├── cli.py                 # CLI entry point
│   └── web.py                 # Gradio Web UI
├── vision/
│   ├── tracker.py             # ByteTrack tracking
│   ├── deepsort_tracker.py    # DeepSORT tracking
│   ├── team_classifier.py     # HSV K-Means team assignment
│   ├── team_classifier_keypoint.py  # keypoint + LAB team assignment
│   ├── label_utils.py         # shared label utilities
│   ├── ball_detector.py       # dedicated ball detection
│   ├── pitch_keypoint_detector.py   # pitch keypoint detection
│   ├── pose.py                # pose estimation
│   └── shot_detector.py       # shot-cut (hard-cut) detection
├── world/
│   ├── homography.py          # homography transform
│   ├── auto_calibration.py    # per-frame auto-calibration
│   ├── track_filter.py        # BEV Kalman smoothing
│   └── pinhole_ground.py      # pinhole camera calibration
├── pitch/
│   └── observation.py         # pitch observation data
├── io/
│   └── export.py              # JSONL/CSV export
├── ui/
│   ├── overlay.py             # annotation overlay rendering
│   └── radar.py               # radar (bird's-eye) rendering
├── protocols.py               # 7 Protocol interface definitions
├── configs/                   # tracker YAML configs
├── data/                      # dataset conversion utilities
└── eval/                      # detection/tracking/projection evaluation
scripts/
├── train_module1.sh                # Module 1 training
├── train_module3b.sh               # Module 3B training
├── download_models.sh              # model weight download
├── download_soccernet_tracking.sh  # SoccerNet Tracking data download
├── make_demo_gif.sh                # demo GIF generation
└── prepare_yolo_dataset.py         # dataset preparation
tests/                         # unit + end-to-end tests
```

---

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Covers core algorithms (homography, Kalman filtering, team clustering, coordinate
calibration, data export) plus an end-to-end pipeline (`tests/test_pipeline_e2e.py`:
synthetic video → trajectory output). CI runs automatically on Python 3.10 + 3.12.

---

## Known limitations

An honest note on the current capabilities, to avoid misuse:

- **World coordinates depend on the keypoint model**: `--pitch-keypoint-model` needs the
  Roboflow weights, and detection drops noticeably on low-res (<720p), close-up, and
  replay-heavy broadcast footage.
- **Track fragmentation**: roughly 3–5× fragmentation on real broadcasts (occlusion,
  cross-shot, and replays split IDs); being improved with Re-ID.
- **Ball detection rate**: ~12% with the general model, ~45% with the dedicated model;
  the 6-class model's ball mAP is only 0.277.
- **Team assignment**: HSV K-Means fails on similar/desaturated kits; work around it
  with `--team-colors` or the 6-class `--team-class-model`.
- **Single camera**: no multi-camera fusion; ~10–15 fps on CPU, no GPU/TensorRT tuning.
- **Jersey-number recognition (OCR) is not implemented** — it's a planned item only.

---

## Related research

<details>
<summary>SoccerNet ecosystem</summary>

[SoccerNet](https://www.soccer-net.org) — an open benchmark for football video
understanding, with annual CVPR challenges.

| Repo | Task |
|------|------|
| [sn-gamestate](https://github.com/SoccerNet/sn-gamestate) | game-state reconstruction (detection + Re-ID + calibration + bird's-eye) |
| [SoccerNet-v2](https://github.com/SoccerNet/SoccerNet) | action recognition, 550 matches |
| [sn-tracking](https://github.com/SoccerNet/sn-tracking) | multi-object tracking |

</details>

<details>
<summary>Camera calibration / homography</summary>

| Project | Description |
|---------|-------------|
| [TVCalib](https://github.com/mm4spa/tvcalib) (WACV 2023) | pitch registration as camera calibration [\[paper\]](https://arxiv.org/abs/2207.11709) |
| [H-RANSAC](https://arxiv.org/abs/2310.04912) (2023) | descriptor-free homography estimation |

</details>

<details>
<summary>Player-tracking frameworks</summary>

| Project | Description |
|---------|-------------|
| [TrackLab](https://github.com/TrackingLaboratory/tracklab) | SoccerNet GSR baseline framework |
| [Roboflow Sports](https://github.com/roboflow/sports) | full YOLO + ByteTrack + K-Means + radar demo |

</details>

---

## License

MIT — see [LICENSE](LICENSE).
