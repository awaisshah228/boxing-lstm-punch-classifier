"""
Evaluate the trained LSTM: per-class precision/recall + a confusion matrix.

Uses the SAME stratified split as train.py (same seed), so the test set here
is exactly the held-out set the model never trained on.

Usage:
    python evaluate.py
    python evaluate.py --weights models/lstm_model.pt --split test
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from model import PunchLSTM
from train import SequenceDataset, collect_samples, stratified_split


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_confusion(cm, classes):
    width = max(len(c) for c in classes) + 1
    header = " " * (width + 2) + " ".join(f"{c[:6]:>7}" for c in classes)
    print("\nConfusion matrix  (rows = true, cols = predicted):")
    print(header)
    for i, row in enumerate(cm):
        cells = " ".join(f"{v:>7}" for v in row)
        print(f"{classes[i]:>{width}}  {cells}")


def print_per_class(cm, classes):
    print("\nPer-class metrics:")
    print(f"  {'class':<12}{'precision':>10}{'recall':>10}{'f1':>8}{'support':>9}")
    for i, name in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  {name:<12}{prec:>10.3f}{rec:>10.3f}{f1:>8.3f}{support:>9}")
    acc = np.trace(cm) / cm.sum() if cm.sum() else 0.0
    print(f"\n  overall accuracy: {acc:.3f}  ({np.trace(cm)}/{cm.sum()})")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(config.DEFAULT_WEIGHTS))
    p.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    if args.device is None:
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)

    samples = collect_samples()
    train_s, val_s, test_s = stratified_split(
        samples, config.TRAIN_FRAC, config.VAL_FRAC, config.SEED)
    chosen = {"test": test_s, "val": val_s, "train": train_s,
              "all": samples}[args.split]
    if not chosen:
        raise SystemExit(f"the '{args.split}' split is empty")

    loader = DataLoader(SequenceDataset(chosen, augment=False), batch_size=32)

    model = PunchLSTM().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device)
        preds = model(x).argmax(1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(y.numpy().tolist())

    cm = confusion_matrix(y_true, y_pred, config.NUM_CLASSES)
    print(f"Weights: {args.weights}")
    print(f"Split:   {args.split}  ({len(chosen)} sequences)")
    print_confusion(cm, config.CLASSES)
    print_per_class(cm, config.CLASSES)

    # Quick reading guide
    print("\nHow to read this:")
    print("  - big numbers OFF the diagonal = classes the model confuses")
    print("  - low recall for a class = model misses it (needs more/clearer data)")
    print("  - low precision = model over-predicts it (often the 'idle' class)")


if __name__ == "__main__":
    main()
