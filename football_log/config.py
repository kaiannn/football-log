"""共享常量与默认配置。"""

from pathlib import Path

MODULE1_WEIGHTS = "runs/module1_v1/weights/best.pt"
DEFAULT_MODEL = MODULE1_WEIGHTS if Path(MODULE1_WEIGHTS).is_file() else "yolov8n.pt"

MODULE1_CLASS_IDS = {"player": [0], "ball": [1], "referee": [2]}

PITCH_KP_WEIGHTS = "runs/roboflow/football-pitch-detection.pt"
BALL_WEIGHTS = "runs/roboflow/football-ball-detection.pt"

# Auto-detect available models for defaults
DEFAULT_PITCH_KP_MODEL = PITCH_KP_WEIGHTS if Path(PITCH_KP_WEIGHTS).is_file() else None
DEFAULT_BALL_MODEL = BALL_WEIGHTS if Path(BALL_WEIGHTS).is_file() else None

# Default tracker: BoT-SORT + Re-ID (best ID stability with camera motion compensation)
DEFAULT_TRACKER = "botsort+reid"
