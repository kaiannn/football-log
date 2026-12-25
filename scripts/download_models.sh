#!/usr/bin/env bash
#
# 下载跑通管线所需的模型权重。
#
#   - yolov8n.pt                          → ultralytics 首次运行时自动下载（兜底检测）
#   - module1_v1/weights/best.pt          → 作者自训练 Module 1（MIT），GitHub Releases
#   - module3b_v1/weights/best.pt         → 作者自训练 Module 3B（MIT），GitHub Releases
#   - football-pitch-detection.pt         → 32 点关键点模型（AGPL-3.0，Roboflow）
#   - football-ball-detection.pt          → 专用球检测模型（AGPL-3.0，Roboflow）
#
# 用法：
#   ./scripts/download_models.sh
#
# 自训练权重从 GitHub Releases 下载（tag 可用 WEIGHTS_TAG 覆盖，无需 key）。
# Roboflow 模型优先从 Releases 下载，失败则引导用免费 API key 兜底。
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WEIGHTS_TAG="${WEIGHTS_TAG:-weights-v1}"
BASE_URL="https://github.com/kaiannn/football-log/releases/download/${WEIGHTS_TAG}"

say()  { printf '\033[1;36m[download-models]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[download-models]\033[0m %s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1) 预热 yolov8n.pt（无权重也能跑「仅轨迹」管线）
# ---------------------------------------------------------------------------
say "预热 yolov8n.pt（兜底检测模型，ultralytics 首次运行会自动下载）"
python3 - <<'PY'
from ultralytics import YOLO
YOLO("yolov8n.pt")
print("yolov8n.pt OK")
PY

# ---------------------------------------------------------------------------
# 2) 下载权重
# ---------------------------------------------------------------------------
mkdir -p runs/roboflow runs/module1_v1/weights runs/module3b_v1/weights

download() {
    local src="$1" dst="$2"
    if [[ -f "$dst" ]]; then
        say "已存在，跳过 $dst"
        return 0
    fi
    say "下载 $src → $dst"
    if curl -fL --retry 3 --connect-timeout 20 -o "$dst" "$BASE_URL/$src"; then
        return 0
    fi
    warn "下载失败：$BASE_URL/$src"
    rm -f "$dst"
    return 1
}

# 自训练权重（GitHub Releases）
download module1_v1-best.pt runs/module1_v1/weights/best.pt || true
download module3b_v1-best.pt runs/module3b_v1/weights/best.pt || true
# Roboflow 模型（优先 Releases，失败走 API key 兜底）
download football-pitch-detection.pt runs/roboflow/football-pitch-detection.pt || true
download football-ball-detection.pt    runs/roboflow/football-ball-detection.pt || true

# ---------------------------------------------------------------------------
# 3) 兜底：Roboflow 模型仍缺失时，提示 API key 手动下载
# ---------------------------------------------------------------------------
if [[ ! -f runs/roboflow/football-pitch-detection.pt || ! -f runs/roboflow/football-ball-detection.pt ]]; then
    warn "部分 Roboflow 模型未从 Releases 获取。手动兜底（免费 API key，https://app.roboflow.com → Settings）："
    warn "  export ROBOFLOW_API_KEY=你的key && pip install roboflow"
    warn "  pitch: https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi"
    warn "  ball : https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg"
    warn "下载后放到 runs/roboflow/football-pitch-detection.pt 与 football-ball-detection.pt"
fi

say "完成。可运行：python3 run.py --video match.mp4 --no-ui --pitch-keypoint-model runs/roboflow/football-pitch-detection.pt --bev-smoothing"
