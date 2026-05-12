"""
Build ONE training sequence (.npy) from a folder of frame images.

Use this when you already have a clip of a single action as separate image
files (e.g. extracted with ffmpeg) and want to add it to the dataset.

The folder should contain ~SEQ_LEN consecutive frames of ONE action,
in sortable filename order (frame_0001.jpg, frame_0002.jpg, ...).
  - More than SEQ_LEN frames -> the middle SEQ_LEN are used.
  - Fewer than SEQ_LEN frames -> the sequence is padded by repeating ends.

Usage:
    python sequence_from_frames.py --frames my_jab_clip/ --class jab
    python sequence_from_frames.py --frames clips/cross_07/ --class cross --name fight3_cross07
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config
from model import normalize_keypoints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True, type=Path,
                   help="folder of consecutive frame images for ONE action")
    p.add_argument("--class", dest="cls", required=True, choices=config.CLASSES,
                   help="which action this clip is")
    p.add_argument("--name", default=None,
                   help="output filename stem (default: the frames folder name)")
    p.add_argument("--yolo-model", default=config.YOLO_POSE_MODEL)
    p.add_argument("--conf", type=float, default=0.35)
    args = p.parse_args()

    if not args.frames.is_dir():
        raise SystemExit(f"not a folder: {args.frames}")
    config.ensure_dirs()

    img_paths = sorted([q for q in args.frames.iterdir()
                        if q.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not img_paths:
        raise SystemExit(f"no images in {args.frames}")

    model = YOLO(args.yolo_model)

    feats_list: list[np.ndarray] = []
    last_good: np.ndarray | None = None
    for ip in img_paths:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        r = model.predict(img, classes=[0], conf=args.conf, verbose=False)[0]
        feats = None
        if (r.keypoints is not None and len(r.keypoints)
                and r.boxes is not None and len(r.boxes)):
            xy    = r.keypoints.xy.cpu().numpy()
            kconf = r.keypoints.conf.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy()
            i = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())
            feats = normalize_keypoints(xy[i], kconf[i])
        if feats is None:
            feats = last_good                       # carry forward if pose failed
        else:
            last_good = feats
        if feats is not None:
            feats_list.append(feats)

    if not feats_list:
        raise SystemExit("could not extract a usable pose from any frame")

    # Normalize length to exactly SEQ_LEN
    L = config.SEQ_LEN
    if len(feats_list) > L:
        start = (len(feats_list) - L) // 2          # take the middle window
        feats_list = feats_list[start:start + L]
    elif len(feats_list) < L:
        # pad: repeat first frame at the front, last frame at the back
        need = L - len(feats_list)
        front = need // 2
        back = need - front
        feats_list = ([feats_list[0]] * front) + feats_list + ([feats_list[-1]] * back)

    seq = np.stack(feats_list).astype(np.float32)
    assert seq.shape == (L, config.NUM_FEATURES), seq.shape

    stem = args.name or args.frames.name
    out = config.SEQUENCE_DIR / args.cls / f"{stem}.npy"
    np.save(out, seq)
    n = len(list((config.SEQUENCE_DIR / args.cls).glob('*.npy')))
    print(f"saved {args.cls} sequence #{n}  shape={seq.shape}  -> {out}")


if __name__ == "__main__":
    main()
