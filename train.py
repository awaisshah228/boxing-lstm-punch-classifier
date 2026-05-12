"""
Train the LSTM punch classifier on recorded keypoint sequences.

Reads data/sequences/<class>/*.npy, makes a stratified train/val/test split,
trains with class-balanced loss + augmentation, saves the best checkpoint to
models/lstm_model.pt and a training curve to models/training_history.json.

Usage:
    python train.py
    python train.py --epochs 100 --batch 32 --lr 5e-4
"""

import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config
from model import PunchLSTM, augment_sequence


class SequenceDataset(Dataset):
    """Loads (sequence, label) pairs. Optionally applies augmentation."""

    def __init__(self, samples: list[tuple], augment: bool):
        self.samples = samples            # list of (path, label)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        arr = np.load(path).astype(np.float32)
        if arr.shape != (config.SEQ_LEN, config.NUM_FEATURES):
            raise ValueError(f"{path}: bad shape {arr.shape}")
        if self.augment:
            arr = augment_sequence(arr)
        return torch.from_numpy(arr), label


def collect_samples() -> list[tuple]:
    samples = []
    for label, name in enumerate(config.CLASSES):
        for npy in (config.SEQUENCE_DIR / name).glob("*.npy"):
            samples.append((npy, label))
    if not samples:
        raise SystemExit("No data under data/sequences/. Build it with "
                         "label_video.py or record.py first.")
    return samples


def stratified_split(samples: list[tuple], train_f, val_f, seed):
    """Split keeping class proportions in each subset."""
    by_class: dict[int, list] = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * train_f)
        n_va = int(n * val_f)
        train += items[:n_tr]
        val   += items[n_tr:n_tr + n_va]
        test  += items[n_tr + n_va:]
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


def class_weights(train_samples: list[tuple]) -> torch.Tensor:
    """Inverse-frequency weights so rare classes aren't ignored."""
    counts = Counter(label for _, label in train_samples)
    total = sum(counts.values())
    w = torch.ones(config.NUM_CLASSES)
    for c in range(config.NUM_CLASSES):
        if counts.get(c, 0) > 0:
            w[c] = total / (config.NUM_CLASSES * counts[c])
    return w


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / max(1, total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch",  type=int, default=16)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--device", default=None, help="'cpu'/'mps'/'cuda' (default auto)")
    p.add_argument("--no-aug", action="store_true", help="disable augmentation")
    args = p.parse_args()

    if args.device is None:
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    config.ensure_dirs()

    samples = collect_samples()
    train_s, val_s, test_s = stratified_split(
        samples, config.TRAIN_FRAC, config.VAL_FRAC, config.SEED)

    print(f"Device: {device}")
    print(f"Total {len(samples)}  ->  train {len(train_s)} / "
          f"val {len(val_s)} / test {len(test_s)}")
    counts = Counter(config.CLASSES[l] for _, l in samples)
    for name in config.CLASSES:
        print(f"  {name:<10} {counts.get(name, 0):>4}")

    train_loader = DataLoader(SequenceDataset(train_s, augment=not args.no_aug),
                              batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(SequenceDataset(val_s, augment=False),
                              batch_size=args.batch)
    test_loader  = DataLoader(SequenceDataset(test_s, augment=False),
                              batch_size=args.batch)

    model   = PunchLSTM().to(device)
    optim   = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_s).to(device))

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0
    print()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss = correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optim.step()
            run_loss += loss.item() * x.size(0)
            correct  += (logits.argmax(1) == y).sum().item()
            total    += x.size(0)

        tr_loss = run_loss / max(1, total)
        tr_acc  = correct / max(1, total)
        va_acc  = accuracy(model, val_loader, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        flag = ""
        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), config.DEFAULT_WEIGHTS)
            flag = "  ↳ saved (best)"
        print(f"epoch {epoch:3d}  loss={tr_loss:.3f}  "
              f"train_acc={tr_acc:.3f}  val_acc={va_acc:.3f}{flag}")

    config.HISTORY_JSON.write_text(json.dumps(history, indent=2))

    # Final test on the BEST checkpoint
    model.load_state_dict(torch.load(config.DEFAULT_WEIGHTS, map_location=device))
    te_acc = accuracy(model, test_loader, device)
    print(f"\nBest val acc: {best_val:.3f}   |   Test acc: {te_acc:.3f}")
    print(f"Weights:  {config.DEFAULT_WEIGHTS}")
    print(f"History:  {config.HISTORY_JSON}")
    print("Next: python evaluate.py    (per-class metrics + confusion matrix)")


if __name__ == "__main__":
    main()
