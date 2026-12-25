#!/usr/bin/env bash
#
# 下载 SoccerNet Tracking 数据（视频 + GT），用于跟踪器量化基准（issue #38 / #83）。
#
# 依赖 SoccerNet pip 包（数据已从旧 ownCloud 迁移到 Hugging Face）。
# 部分任务/数据集是 gated 的，可能需要先 `huggingface-cli login` 并在
# https://huggingface.co/SoccerNet 申请访问。
#
# 用法：
#   ./scripts/download_soccernet_tracking.sh [目标目录]
#   SOCCERNET_TASK=tracking SOCCERNET_SPLITS=train,test,challenge ./scripts/download_soccernet_tracking.sh
#
# 默认 task=tracking-2023（当前挑战基准），split=train,test,challenge。
# 经典 2022 任务可用 SOCCERNET_TASK=tracking。
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEST="${1:-data/soccernet}"
TASK="${SOCCERNET_TASK:-tracking-2023}"
SPLITS="${SOCCERNET_SPLITS:-train,test,challenge}"

say()  { printf '\033[1;36m[download-soccernet]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[download-soccernet]\033[0m %s\n' "$*"; }

say "安装 SoccerNet 包"
pip install --quiet SoccerNet 2>/dev/null || pip install SoccerNet

say "下载 task=${TASK} split=${SPLITS} → ${DEST}（数据量约数 GB，请耐心等待）"
SOCCERNET_TASK="$TASK" SOCCERNET_SPLITS="$SPLITS" SOCCERNET_DEST="$DEST" python3 - <<'PY'
import os
from SoccerNet.Downloader import SoccerNetDownloader

task = os.environ["SOCCERNET_TASK"]
splits = [s.strip() for s in os.environ["SOCCERNET_SPLITS"].split(",") if s.strip()]
dest = os.environ["SOCCERNET_DEST"]

downloader = SoccerNetDownloader(LocalDirectory=dest)
downloader.downloadDataTask(task=task, split=splits)
print("下载完成 →", dest)
PY

say "完成。下一步（issue #60 第二部分 / #38）："
say "  1. 把 SoccerNet GT 对齐为 MOT CSV（frame,id,x,y,w,h,conf,cls,vis）"
say "  2. 用 run.py 在下载的视频上跑跟踪，产出 *_tracks.jsonl"
say "  3. 运行：python -m football_log.eval.eval_tracking --pred outputs/xxx_tracks.jsonl --gt <mot.csv>"
