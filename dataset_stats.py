"""
Print statistics about the recorded training sequences and flag problems.

Run this before training to check class balance and data shape sanity.

Usage:
    python dataset_stats.py
"""

import sys
from collections import Counter

import numpy as np

import config


def main():
    config.ensure_dirs()

    counts: Counter = Counter()
    bad_shape: list[str] = []
    bad_values: list[str] = []

    for name in config.CLASSES:
        for npy in sorted((config.SEQUENCE_DIR / name).glob("*.npy")):
            counts[name] += 1
            try:
                arr = np.load(npy)
            except Exception as e:
                bad_values.append(f"{npy.name}: cannot load ({e})")
                continue
            if arr.shape != (config.SEQ_LEN, config.NUM_FEATURES):
                bad_shape.append(f"{npy.name}: shape {arr.shape} "
                                 f"(expected {(config.SEQ_LEN, config.NUM_FEATURES)})")
            if not np.isfinite(arr).all():
                bad_values.append(f"{npy.name}: contains NaN/Inf")

    total = sum(counts.values())
    print("=" * 50)
    print(f"Dataset: {config.SEQUENCE_DIR}")
    print(f"Total sequences: {total}")
    print("=" * 50)

    if total == 0:
        print("\nNo data yet. Build it with:")
        print("  python label_video.py --video <fight.mp4>   (from footage)")
        print("  python record.py                            (from webcam)")
        sys.exit(0)

    # Per-class bar chart
    longest = max(len(c) for c in config.CLASSES)
    peak = max(counts.values()) if counts else 1
    for name in config.CLASSES:
        n = counts.get(name, 0)
        bar = "#" * int(40 * n / peak) if peak else ""
        print(f"  {name:<{longest}}  {n:>4}  {bar}")

    # Warnings
    print()
    present = [c for c in config.CLASSES if counts.get(c, 0) > 0]
    missing = [c for c in config.CLASSES if counts.get(c, 0) == 0]
    if missing:
        print(f"⚠  No samples for: {', '.join(missing)} — the model can never "
              f"predict these. Record some, or remove them from CLASSES in config.py.")
    low = [c for c in present if counts[c] < 20]
    if low:
        print(f"⚠  Very few samples (<20) for: {', '.join(low)} — collect more "
              f"for reliable training (aim 30+ minimum, 100+ for quality).")
    if present:
        mx, mn = max(counts[c] for c in present), min(counts[c] for c in present)
        if mx > 3 * mn:
            print(f"⚠  Class imbalance: largest class is {mx/mn:.1f}x the smallest. "
                  f"train.py applies class weights automatically, but collecting "
                  f"more of the rare classes helps more.")
    if bad_shape:
        print(f"\n✗  {len(bad_shape)} files with wrong shape:")
        for s in bad_shape[:10]:
            print(f"     {s}")
    if bad_values:
        print(f"\n✗  {len(bad_values)} files with bad values:")
        for s in bad_values[:10]:
            print(f"     {s}")

    if not (missing or low or bad_shape or bad_values):
        print("✓  Dataset looks healthy. Run: python train.py")


if __name__ == "__main__":
    main()
