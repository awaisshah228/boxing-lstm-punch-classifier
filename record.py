"""
Record labeled keypoint sequences from your WEBCAM (for quick prototyping).

For building a real dataset from fight footage, use label_video.py instead.

Workflow:
    1. Stand in front of the webcam.
    2. Press a number key (0-N) to start recording that class.
    3. Perform the action — SEQ_LEN frames are captured automatically.
    4. Repeat. Aim for 30+ samples per class to start, 100+ for quality.
    5. Press q to quit.

Saved as: data/sequences/<class>/<timestamp>.npy   shape (SEQ_LEN, NUM_FEATURES)

Usage:
    python record.py
    python record.py --source 1            # second camera
"""

import argparse
import time

import cv2
import numpy as np
from ultralytics import YOLO

import config
from model import normalize_keypoints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="webcam index, or video path")
    p.add_argument("--model", default=config.YOLO_POSE_MODEL)
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()

    config.ensure_dirs()
    pose_model = YOLO(args.model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open source: {args.source}")

    print("=== Webcam Action Recorder ===")
    for i, name in enumerate(config.CLASSES):
        print(f"  {i} = {name}")
    print("  q = quit\n")

    recording_class: int | None = None
    buffer: list[np.ndarray] = []

    def count_for(name: str) -> int:
        return len(list((config.SEQUENCE_DIR / name).glob("*.npy")))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        r = pose_model.predict(frame, classes=[0], conf=args.conf,
                               verbose=False)[0]

        feats = None
        if (r.keypoints is not None and len(r.keypoints)
                and r.boxes is not None and len(r.boxes)):
            xy    = r.keypoints.xy.cpu().numpy()
            kconf = r.keypoints.conf.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy()
            i = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())
            feats = normalize_keypoints(xy[i], kconf[i])
            for k in range(17):
                if kconf[i, k] > config.KPT_CONF_THRESH:
                    px, py = xy[i, k]
                    cv2.circle(frame, (int(px), int(py)), 4, (0, 255, 0), -1)

        if recording_class is not None:
            if feats is not None:
                buffer.append(feats)
            name = config.CLASSES[recording_class]
            cv2.putText(frame, f"REC {name}  [{len(buffer)}/{config.SEQ_LEN}]",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            if len(buffer) >= config.SEQ_LEN:
                arr = np.stack(buffer)
                out = config.SEQUENCE_DIR / name / f"{int(time.time()*1000)}.npy"
                np.save(out, arr)
                print(f"  saved {name} #{count_for(name)} -> {out.name}")
                buffer, recording_class = [], None
        else:
            cv2.putText(frame, "Press 0-N to record  |  q to quit",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            line = "  ".join(f"{i}:{n}({count_for(n)})"
                             for i, n in enumerate(config.CLASSES))
            cv2.putText(frame, line, (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

        cv2.imshow("recorder", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        for i in range(len(config.CLASSES)):
            if key == ord(str(i)) and recording_class is None:
                recording_class, buffer = i, []
                print(f"recording '{config.CLASSES[i]}'...")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
