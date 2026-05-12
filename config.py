"""
Central configuration for the hybrid YOLO-pose + LSTM punch detector.

Everything else (model.py, record.py, label_video.py, train.py, evaluate.py,
predict.py) imports from here, so this is the ONE place to change classes,
sequence length, paths, or hyperparameters.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_DIR     = Path(__file__).parent
DATA_DIR        = PROJECT_DIR / "data"
RAW_VIDEO_DIR   = DATA_DIR / "raw_videos"          # put source .mp4 fights here
SEQUENCE_DIR    = DATA_DIR / "sequences"           # sequences/<class>/<id>.npy
CLIP_DIR        = DATA_DIR / "clips"               # optional .mp4 previews of seqs
MODEL_DIR       = PROJECT_DIR / "models"
DEFAULT_WEIGHTS = MODEL_DIR / "lstm_model.pt"
HISTORY_JSON    = MODEL_DIR / "training_history.json"

# ── Action classes (folder names under data/sequences/) ────────────────────
# Order matters — the index is the class id used in the model.
CLASSES = ["idle", "jab", "cross", "hook", "uppercut", "block", "slip"]
NUM_CLASSES = len(CLASSES)

# ── Sequence + feature definition ──────────────────────────────────────────
SEQ_LEN = 30                       # frames per sequence (~1 s at 30 fps)

# COCO-17 keypoint indices for the upper body — the parts that matter for boxing
# 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips (hips = body-center ref)
UPPER_BODY_KPTS = [5, 6, 7, 8, 9, 10, 11, 12]
NUM_FEATURES = len(UPPER_BODY_KPTS) * 2            # x, y per keypoint = 16

# Left/right keypoint index pairs *within the feature vector* (for flip aug):
#   feature idx 0<->1 shoulders, 2<->3 elbows, 4<->5 wrists, 6<->7 hips
FLIP_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]

KPT_CONF_THRESH = 0.30             # ignore keypoints below this confidence

# ── Model hyperparameters ──────────────────────────────────────────────────
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3

# ── Training ───────────────────────────────────────────────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# test fraction = 1 - TRAIN_FRAC - VAL_FRAC = 0.15
SEED       = 42

# Data augmentation (training set only). Flip is OFF by default — turn it on
# only if you want the model to be stance-agnostic (orthodox == southpaw).
AUG_NOISE_STD     = 0.02           # gaussian noise on normalized coords
AUG_SCALE_JITTER  = 0.10           # ±10% random rescale (body-size robustness)
AUG_FLIP_PROB     = 0.0            # 0.0 = never flip; 0.5 = flip half the time

# ── YOLO pose model ────────────────────────────────────────────────────────
# n = fastest, x = most accurate. Auto-downloads on first use.
YOLO_POSE_MODEL = "yolov8n-pose.pt"


def ensure_dirs() -> None:
    """Create the directory tree if it doesn't exist yet."""
    for d in (RAW_VIDEO_DIR, CLIP_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        (SEQUENCE_DIR / cls).mkdir(parents=True, exist_ok=True)
