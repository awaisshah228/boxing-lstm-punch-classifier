"""
Real-time hybrid YOLO-pose + LSTM action prediction.

Pipeline:
    frame -> YOLO-pose -> normalize keypoints -> push into SEQ_LEN ring buffer
          -> LSTM(buffer) -> action class -> on-screen label (smoothed)

Usage:
    python predict.py                                    # webcam (camera 0)
    python predict.py --source 1                         # webcam (camera 1)
    python predict.py --source ../morrell_vs_za.mp4      # any video file
    python predict.py --source fight.mp4 --out out.mp4   # also save annotated video
"""

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config
from model import PunchLSTM, normalize_keypoints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="webcam index or video path")
    p.add_argument("--weights", type=Path, default=config.DEFAULT_WEIGHTS)
    p.add_argument("--yolo-model", default=config.YOLO_POSE_MODEL)
    p.add_argument("--device", default=None)
    p.add_argument("--conf", type=float, default=0.4, help="YOLO person conf")
    p.add_argument("--smoothing", type=int, default=5,
                   help="commit a label only after N identical predictions")
    p.add_argument("--out", type=Path, default=None, help="optional output video")
    args = p.parse_args()

    if args.device is None:
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)

    if not args.weights.exists():
        raise SystemExit(f"No weights at {args.weights}. Run train.py first.")
    lstm = PunchLSTM().to(device)
    lstm.load_state_dict(torch.load(args.weights, map_location=device))
    lstm.eval()

    yolo = YOLO(args.yolo_model)

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open source: {args.source}")

    writer = None
    if args.out:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(args.out),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    buf: deque = deque(maxlen=config.SEQ_LEN)
    recent: deque = deque(maxlen=args.smoothing)
    label = "warming up..."

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        r = yolo.predict(frame, classes=[0], conf=args.conf, verbose=False)[0]
        if (r.keypoints is not None and len(r.keypoints)
                and r.boxes is not None and len(r.boxes)):
            xy    = r.keypoints.xy.cpu().numpy()
            kconf = r.keypoints.conf.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy()
            i = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())

            feats = normalize_keypoints(xy[i], kconf[i])
            if feats is not None:
                buf.append(feats)
                if len(buf) == config.SEQ_LEN:
                    x = torch.from_numpy(np.stack(buf)).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(lstm(x), dim=1)[0]
                        pred = int(probs.argmax())
                        conf_v = float(probs[pred])
                    recent.append(pred)
                    if len(recent) == args.smoothing and len(set(recent)) == 1:
                        label = f"{config.CLASSES[pred]} ({conf_v:.2f})"

            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for k in range(17):
                if kconf[i, k] > config.KPT_CONF_THRESH:
                    px, py = xy[i, k]
                    cv2.circle(frame, (int(px), int(py)), 4, (0, 255, 255), -1)

        cv2.rectangle(frame, (10, 10), (540, 100), (0, 0, 0), -1)
        cv2.putText(frame, f"action: {label}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, f"buffer: {len(buf)}/{config.SEQ_LEN}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        if writer:
            writer.write(frame)
        cv2.imshow("hybrid yolo+lstm", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
        print(f"saved -> {args.out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
