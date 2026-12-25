#!/usr/bin/env bash
#
# 下载跑通「推荐世界坐标管线」所需的模型权重。
#
#   - yolov8n.pt                          → ultralytics 首次运行时自动下载（兜底检测）
#   - football-pitch-detection.pt         → Roboflow Universe（32 点关键点，需 API key）
#   - football-ball-detection.pt          → Roboflow Universe（专用球检测，需 API key）
#   - module1_v1/weights/best.pt          → 作者自训练权重（尚未公开托管，见下方说明）
#   - module3b_v1/weights/best.pt         → 作者自训练权重（尚未公开托管，见下方说明）
#
# 用法：
#   ROBOFLOW_API_KEY=你的key ./scripts/download_models.sh
#
# Roboflow API key 可在 https://app.roboflow.com → Settings → Roboflow API 免费获取。
# 没有 key 时，脚本只预热 yolov8n.pt，并打印其余模型的获取方式。
#
set -euo pipefail

# 仓库根目录（脚本所在目录的上一级）
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUNS_ROBOFLOW="$ROOT/runs/roboflow"

# 可选覆盖：Roboflow 项目版本号（默认 pitch=1、ball=2）
PITCH_VERSION="${PITCH_VERSION:-1}"
BALL_VERSION="${BALL_VERSION:-2}"

say()  { printf '\033[1;36m[download-models]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[download-models]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1) 预热 yolov8n.pt（无 key 也能跑通「仅轨迹」管线）
# ---------------------------------------------------------------------------
say "预热 yolov8n.pt（兜底检测模型，ultralytics 首次运行会自动下载）"
python3 - <<'PY'
from ultralytics import YOLO
YOLO("yolov8n.pt")
print("yolov8n.pt OK")
PY

# ---------------------------------------------------------------------------
# 2) Roboflow 模型（需要 API key）
# ---------------------------------------------------------------------------
if [[ -z "${ROBOFLOW_API_KEY:-}" ]]; then
    warn "未设置 ROBOFLOW_API_KEY，跳过 Roboflow 模型下载。"
    warn "世界坐标需要 32 点关键点模型，手动下载："
    warn "  pitch: https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi"
    warn "  ball : https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg"
    warn "下载后把权重放到："
    warn "  $RUNS_ROBOFLOW/football-pitch-detection.pt"
    warn "  $RUNS_ROBOFLOW/football-ball-detection.pt"
else
    say "下载 Roboflow 模型（pitch=$PITCH_VERSION, ball=$BALL_VERSION）"
    pip install --quiet roboflow 2>/dev/null || pip install roboflow
    ROBOFLOW_API_KEY="$ROBOFLOW_API_KEY" \
    PITCH_VERSION="$PITCH_VERSION" \
    BALL_VERSION="$BALL_VERSION" \
    RUNS_ROBOFLOW="$RUNS_ROBOFLOW" \
    python3 - <<'PY'
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
dest_dir = os.environ["RUNS_ROBOFLOW"]
os.makedirs(dest_dir, exist_ok=True)

def download(project_id, version, dest):
    proj = rf.workspace("roboflow-jvuqo").project(project_id)
    ver = proj.version(int(version))
    model = ver.model
    model.download(dest)
    print(f"  -> {dest}")

try:
    download("football-field-detection-f07vi", os.environ["PITCH_VERSION"],
             os.path.join(dest_dir, "football-pitch-detection.pt"))
    download("football-ball-detection-rejhg", os.environ["BALL_VERSION"],
             os.path.join(dest_dir, "football-ball-detection.pt"))
except Exception as exc:  # noqa: BLE001
    print(f"\n[!] Roboflow 下载失败：{exc}\n")
    print("    手动下载（Universe 页面 → 选择版本 → 导出 YOLO 权重）：")
    print("      https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi")
    print("      https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg")
    print(f"    下载后放到 {dest_dir}/football-pitch-detection.pt 与 football-ball-detection.pt")
PY
fi

# ---------------------------------------------------------------------------
# 3) 作者自训练权重（Module 1 / Module 3B）——尚未公开托管
# ---------------------------------------------------------------------------
warn "Module 1 / Module 3B 自训练权重（runs/module1_v1、runs/module3b_v1）尚未公开托管。"
warn "未提供时，检测回退到 yolov8n.pt；分队回退到 HSV K-Means。"
warn "如需复现 6-class 分队或裁判识别，请先按 scripts/train_module1.sh / train_module3b.sh 训练，"
warn "或等待权重托管后更新本脚本（见 issue：模型权重托管方案）。"

say "完成。可运行：python3 run.py --video match.mp4 --no-ui --pitch-keypoint-model runs/roboflow/football-pitch-detection.pt --bev-smoothing"
