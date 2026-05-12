"""
LSTM model + keypoint normalization + data augmentation.

The LSTM consumes a sequence of normalized upper-body keypoints
(shape SEQ_LEN x NUM_FEATURES) and outputs class logits.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from config import (
    AUG_FLIP_PROB, AUG_NOISE_STD, AUG_SCALE_JITTER,
    DROPOUT, FLIP_PAIRS, HIDDEN_SIZE, KPT_CONF_THRESH,
    NUM_CLASSES, NUM_FEATURES, NUM_LAYERS, UPPER_BODY_KPTS,
)


class PunchLSTM(nn.Module):
    """Stacked LSTM + small classifier head."""

    def __init__(self,
                 num_features: int = NUM_FEATURES,
                 hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS,
                 num_classes: int = NUM_CLASSES,
                 dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, num_features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])           # classify final timestep state


# ── Keypoint normalization ─────────────────────────────────────────────────

def normalize_keypoints(kpts_xy: np.ndarray,
                        kpts_conf: np.ndarray,
                        conf_thresh: float = KPT_CONF_THRESH) -> Optional[np.ndarray]:
    """
    Raw YOLO pose output -> body-centered, scale-invariant feature vector.

    Args:
        kpts_xy:   (17, 2) pixel coordinates
        kpts_conf: (17,)   per-keypoint confidence

    Returns:
        (NUM_FEATURES,) float32 vector, or None if the pose is unusable
        (missing shoulders/hips, or degenerate scale).
    """
    required = (5, 6, 11, 12)                     # both shoulders + both hips
    if any(kpts_conf[i] < conf_thresh for i in required):
        return None

    hip_center      = (kpts_xy[11] + kpts_xy[12]) / 2.0
    shoulder_center = (kpts_xy[5]  + kpts_xy[6])  / 2.0
    scale = float(np.linalg.norm(shoulder_center - hip_center))   # torso length
    if scale < 1e-3:
        return None

    feats: list[float] = []
    for kp in UPPER_BODY_KPTS:
        if kpts_conf[kp] < conf_thresh:
            feats.extend([0.0, 0.0])              # missing -> body center (=0)
        else:
            feats.extend(((kpts_xy[kp] - hip_center) / scale).tolist())
    return np.asarray(feats, dtype=np.float32)


# ── Data augmentation (training only) ──────────────────────────────────────

def augment_sequence(seq: np.ndarray,
                     flip_prob: float = AUG_FLIP_PROB,
                     noise_std: float = AUG_NOISE_STD,
                     scale_jitter: float = AUG_SCALE_JITTER) -> np.ndarray:
    """
    Augment one (SEQ_LEN, NUM_FEATURES) sequence:
      * horizontal flip  -> orthodox <-> southpaw (only if flip_prob > 0)
      * scale jitter     -> robustness to different body sizes
      * gaussian noise   -> robustness to pose-estimation jitter

    Note on flipping: a flipped left-hand jab becomes a right-hand jab. That's
    correct IF you want the model to treat "jab" as "lead-hand straight"
    regardless of stance. If you keep separate stance handling, leave
    AUG_FLIP_PROB = 0.0 in config.py.
    """
    out = seq.copy().astype(np.float32)
    n_kpts = out.shape[1] // 2
    pts = out.reshape(len(out), n_kpts, 2)        # (T, kpts, 2)

    if flip_prob > 0.0 and np.random.rand() < flip_prob:
        pts[..., 0] *= -1.0                       # mirror x
        for a, b in FLIP_PAIRS:                   # swap left<->right joints
            pts[:, [a, b]] = pts[:, [b, a]]

    if scale_jitter > 0.0:
        pts *= (1.0 + np.random.uniform(-scale_jitter, scale_jitter))

    if noise_std > 0.0:
        pts += np.random.normal(0.0, noise_std, pts.shape).astype(np.float32)

    return pts.reshape(len(out), -1).astype(np.float32)
