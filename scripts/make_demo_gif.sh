#!/usr/bin/env bash
#
# 生成 demo GIF：标注叠加视频 + 雷达俯视图 并排，压缩成 GIF 用于 README。
#
# 用法：
#   ./scripts/make_demo_gif.sh [video] [start_sec] [duration_sec]
#
# 默认用 test_videos/manutd_30s.mp4，从第 2 秒截 8 秒。
# 产物：assets/demo.gif（并排 GIF）+ assets/demo_overlay.mp4 + assets/demo_radar.mp4
#
# 依赖：ffmpeg（转码/拼接/压 GIF），python3 + 关键点/球模型（见 download_models.sh）。
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VIDEO="${1:-test_videos/manutd_30s.mp4}"
START="${2:-2}"
DURATION="${3:-8}"

PITCH_MODEL="runs/roboflow/football-pitch-detection.pt"
BALL_MODEL="runs/roboflow/football-ball-detection.pt"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p assets

say() { printf '\033[1;36m[make-demo-gif]\033[0m %s\n' "$*"; }

if [[ ! -f "$PITCH_MODEL" ]]; then
    echo "缺少关键点模型 $PITCH_MODEL，先运行 ./scripts/download_models.sh" >&2
    exit 1
fi

# 1) 裁剪片段（重新编码以拿到干净的关键帧）
CLIP="$WORK/clip.mp4"
say "裁剪视频：$VIDEO @ ${START}s + ${DURATION}s"
ffmpeg -y -loglevel error -ss "$START" -i "$VIDEO" -t "$DURATION" \
    -c:v libx264 -preset fast -crf 20 -an "$CLIP"

# 2) 跑管线：保存标注叠加 + 雷达俯视图
OUT="$WORK/out"
say "跑管线（关键点 + 球模型 + BEV 平滑 + 保存视频/雷达）"
python3 run.py --video "$CLIP" --no-ui \
    --output-dir "$OUT" \
    --pitch-keypoint-model "$PITCH_MODEL" \
    --ball-model "$BALL_MODEL" \
    --bev-smoothing \
    --save-video --save-radar

# 3) 并排拼接（统一到 540 高度），再压成 GIF
OVERLAY="$OUT/clip_overlay.mp4"
RADAR="$OUT/clip_radar.mp4"
say "并排拼接 overlay + radar"
ffmpeg -y -loglevel error -i "$OVERLAY" -i "$RADAR" \
    -filter_complex "[0:v]scale=-1:540[o];[1:v]scale=-1:540[r];[o][r]hstack=inputs=2,scale=trunc(iw/2)*2:trunc(ih/2)*2[v]" \
    -map "[v]" -c:v libx264 -preset fast -crf 20 -an "$WORK/combined.mp4"

say "生成 GIF（fps=10, 宽 880）"
ffmpeg -y -loglevel error -i "$WORK/combined.mp4" \
    -vf "fps=10,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" \
    "$ROOT/assets/demo.gif"

cp "$OVERLAY" "$ROOT/assets/demo_overlay.mp4"
cp "$RADAR" "$ROOT/assets/demo_radar.mp4"

say "完成：assets/demo.gif ($(du -h "$ROOT/assets/demo.gif" | cut -f1))"
