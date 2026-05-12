"""
Build training data by labeling actions in a fight VIDEO.

This is the MAIN dataset-building tool for real footage (YouTube fights,
broadcasts, sparring). It runs YOLO-pose + tracking over the whole video,
then gives you a scrubbing UI to mark when each boxer throws a punch.

Controls (window must be focused):
    space        play / pause
    a / d        step  -1 / +1  frame
    , / .        step -10 / +10 frames
    [ / ]        jump  -1s / +1s
    TAB          switch which detected boxer is "active" (the one you label)
    0 .. N       save a SEQ_LEN-frame window CENTERED on the current frame,
                 for the active boxer, as that class
    u            undo the last saved sequence
    q            quit

Tip: pause right at the MOMENT OF IMPACT of a punch, then press its class key.
The window captures the wind-up before and the retraction after.

Saved as: data/sequences/<class>/<video>_id<track>_f<frame>.npy

Usage:
    python label_video.py --video data/raw_videos/fight1.mp4
    python label_video.py --video fight1.mp4 --stride 2            # every 2nd frame
    python label_video.py --video fight1.mp4 --start 60 --end 240  # only 1:00-4:00
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config
from model import normalize_keypoints


HALF = config.SEQ_LEN // 2
MAX_MISSING_FRAC = 0.40   # reject a window if >40% of frames lack the active track


def process_video(video_path: Path, yolo_model: str, conf: float,
                  stride: int, start_s, end_s):
    """Run pose+tracking over the video. Returns (per_frame, track_ids, fps)."""
    model = YOLO(yolo_model)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    start_f = int(start_s * fps) if start_s else 0
    end_f   = int(end_s * fps) if end_s else total
    print(f"Processing {video_path.name}: {total} frames @ {fps:.1f}fps, "
          f"range [{start_f}, {end_f}), stride {stride}")

    per_frame: dict[int, dict] = {}      # frame_idx -> {track_id: (box_xyxy, feats|None)}
    track_ids_seen: set[int] = set()

    frame_idx = -1
    for r in model.track(source=str(video_path), classes=[0], conf=conf,
                         persist=True, tracker="bytetrack.yaml",
                         stream=True, verbose=False):
        frame_idx += 1
        if frame_idx < start_f or frame_idx >= end_f:
            continue
        if (frame_idx - start_f) % stride != 0:
            continue
        if (r.boxes is None or r.boxes.id is None or r.keypoints is None):
            per_frame[frame_idx] = {}
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        ids   = r.boxes.id.cpu().numpy().astype(int)
        xy    = r.keypoints.xy.cpu().numpy()
        kconf = r.keypoints.conf.cpu().numpy()
        entry = {}
        for b, tid, pts, pc in zip(boxes, ids, xy, kconf):
            entry[int(tid)] = (b, normalize_keypoints(pts, pc))
            track_ids_seen.add(int(tid))
        per_frame[frame_idx] = entry
        if frame_idx % 250 == 0:
            print(f"  ...frame {frame_idx}")

    print(f"Done. {len(per_frame)} frames processed; "
          f"{len(track_ids_seen)} tracks: {sorted(track_ids_seen)}")
    return per_frame, sorted(track_ids_seen), fps


def build_sequence(per_frame, frame_keys, center_idx, track_id):
    """Collect SEQ_LEN feature vectors around center_idx for track_id."""
    pos = frame_keys.index(center_idx)
    lo, hi = pos - HALF, pos + (config.SEQ_LEN - HALF)
    if lo < 0 or hi > len(frame_keys):
        return None, "window runs past start/end of processed range"

    seq, missing, last_good = [], 0, None
    for k in frame_keys[lo:hi]:
        entry = per_frame.get(k, {})
        feats = entry[track_id][1] if (track_id in entry) else None
        if feats is None:
            missing += 1
            feats = last_good if last_good is not None else np.zeros(config.NUM_FEATURES, np.float32)
        else:
            last_good = feats
        seq.append(feats)

    if missing > config.SEQ_LEN * MAX_MISSING_FRAC:
        return None, f"track {track_id} missing in {missing}/{config.SEQ_LEN} frames"
    return np.stack(seq).astype(np.float32), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--yolo-model", default=config.YOLO_POSE_MODEL)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    p.add_argument("--start", type=float, default=None, help="start time (seconds)")
    p.add_argument("--end", type=float, default=None, help="end time (seconds)")
    args = p.parse_args()

    if not args.video.exists():
        alt = config.RAW_VIDEO_DIR / args.video.name
        if alt.exists():
            args.video = alt
        else:
            raise SystemExit(f"video not found: {args.video}")

    config.ensure_dirs()
    per_frame, track_ids, fps = process_video(
        args.video, args.yolo_model, args.conf, args.stride, args.start, args.end)
    if not per_frame or not track_ids:
        raise SystemExit("nothing tracked in the selected range")
    frame_keys = sorted(per_frame.keys())

    cap = cv2.VideoCapture(str(args.video))
    cur = 0
    active = track_ids[0]
    playing = False
    saved_stack: list[Path] = []
    step_1s = max(1, int(round(fps / args.stride)))
    n_keys = len(frame_keys)
    max_digit = min(9, len(config.CLASSES) - 1)

    def count_for(name): return len(list((config.SEQUENCE_DIR / name).glob("*.npy")))

    print("\n=== Labeling UI ===")
    print("space=play  a/d=±1  ,/.=±10  [/]=±1s  TAB=switch boxer  0-{}=save  u=undo  q=quit\n"
          .format(max_digit))

    while True:
        fi = frame_keys[cur]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((480, 854, 3), np.uint8)

        entry = per_frame.get(fi, {})
        for tid, (box, feats) in entry.items():
            x1, y1, x2, y2 = box.astype(int)
            is_active = (tid == active)
            color = (0, 255, 0) if is_active else (140, 140, 140)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_active else 1)
            cv2.putText(frame, f"id{tid}" + ("  <-active" if is_active else ""),
                        (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if feats is None and is_active:
                cv2.putText(frame, "(pose unusable this frame)", (x1, y2 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, f"f{fi} t={fi/fps:5.1f}s [{cur+1}/{n_keys}] "
                           f"active=id{active} {'PLAY' if playing else 'PAUSE'}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(frame, "  ".join(f"{i}:{n}({count_for(n)})"
                                     for i, n in enumerate(config.CLASSES)),
                    (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 200), 1)

        cv2.imshow("label_video", frame)
        key = cv2.waitKey(15 if playing else 0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            playing = not playing
        elif key == ord('a'):
            cur = max(0, cur - 1); playing = False
        elif key == ord('d'):
            cur = min(n_keys - 1, cur + 1); playing = False
        elif key == ord(','):
            cur = max(0, cur - 10); playing = False
        elif key == ord('.'):
            cur = min(n_keys - 1, cur + 10); playing = False
        elif key == ord('['):
            cur = max(0, cur - step_1s); playing = False
        elif key == ord(']'):
            cur = min(n_keys - 1, cur + step_1s); playing = False
        elif key == 9:  # TAB
            active = track_ids[(track_ids.index(active) + 1) % len(track_ids)]
            playing = False
        elif key == ord('u'):
            if saved_stack:
                last = saved_stack.pop()
                last.unlink(missing_ok=True)
                print(f"  undo -> {last.name}")
            else:
                print("  nothing to undo")
        elif ord('0') <= key <= ord(str(max_digit)):
            cls_idx = key - ord('0')
            seq, err = build_sequence(per_frame, frame_keys, fi, active)
            if err:
                print(f"  cannot save: {err}")
            else:
                name = config.CLASSES[cls_idx]
                out = config.SEQUENCE_DIR / name / f"{args.video.stem}_id{active}_f{fi}.npy"
                np.save(out, seq)
                saved_stack.append(out)
                print(f"  saved {name} #{count_for(name)}  (track {active}, frame {fi})")
            playing = False

        if playing:
            cur += 1
            if cur >= n_keys:
                cur, playing = n_keys - 1, False

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone. Next: python dataset_stats.py   then   python train.py")


if __name__ == "__main__":
    main()
