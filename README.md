# Hybrid YOLO-pose + LSTM Punch Classifier

Detects boxing actions (`jab`, `cross`, `hook`, `uppercut`, `block`, `slip`,
`idle`) by combining:

- **YOLOv8-pose** — *spatial*: per-frame skeleton (17 keypoints) for each boxer
- **LSTM** — *temporal*: classifies how those keypoints move over ~1 second

```
            per frame                          sequence of frames
 ┌──────────┐  keypoints  ┌──────────────┐  (30, 16)  ┌────────┐  action
 │ YOLOv8   │ ──────────► │  30-frame    │ ─────────► │  LSTM  │ ──────────►
 │ pose     │             │  ring buffer │            │ (.pt)  │  jab/cross/…
 └──────────┘             └──────────────┘            └────────┘
 17 kpts/person           normalized to body          7 classes
```

A single frame can't tell a *thrown* jab from a *retracted* one — a punch is
movement. The LSTM is the part that understands motion; YOLO just provides the
skeleton it reasons over.

---

## Folder structure

```
lstm_punch/
├── config.py              ← ALL settings: classes, SEQ_LEN, paths, hyperparams
├── model.py               ← LSTM architecture + keypoint normalization + augmentation
│
├── label_video.py         ← build dataset from a fight VIDEO  (the main data tool)
├── record.py              ← build dataset from your WEBCAM     (quick prototyping)
├── dataset_stats.py       ← check class balance / data sanity
│
├── train.py               ← train the LSTM (stratified split, class weights, augmentation)
├── evaluate.py            ← confusion matrix + per-class precision/recall
├── predict.py             ← real-time inference on webcam or video
│
├── data/
│   ├── raw_videos/        ← put source .mp4 fights here
│   ├── sequences/         ← THE TRAINING DATA — one .npy per labeled sequence
│   │   ├── idle/          ←   each file: shape (SEQ_LEN, NUM_FEATURES) = (30, 16)
│   │   ├── jab/
│   │   ├── cross/
│   │   ├── hook/
│   │   ├── uppercut/
│   │   ├── block/
│   │   └── slip/
│   └── clips/             ← (optional) .mp4 previews of sequences for review
└── models/
    ├── lstm_model.pt          ← trained weights (best val checkpoint)
    └── training_history.json  ← loss/accuracy curve
```

---

## How a dataset is structured (read this first)

The model trains on **sequences**, not images. One training example =

- a NumPy array of shape **`(30, 16)`**
  - `30` = `SEQ_LEN` frames (~1 second at 30 fps)
  - `16` = `NUM_FEATURES` = 8 upper-body keypoints × (x, y), **normalized**
    (body-centered + scaled by torso length → position/zoom-invariant)
- stored as a `.npy` file inside the folder named after its class:
  `data/sequences/jab/fight1_id3_f1450.npy` ⇒ this sequence is a **jab**

So building a dataset = producing lots of these `.npy` files, well-balanced
across classes. `label_video.py` and `record.py` both do exactly this; they
just differ in where the frames come from.

### How many do I need?

| Goal | Per class | Total (7 classes) |
|---|---|---|
| It runs / proof of concept | 20–30 | ~200 |
| Decent accuracy | 100+ | ~700+ |
| Robust across fighters/cameras | 300+ | ~2,000+ |

**`idle` is the most important class** — collect it generously (boxers spend
most of the time *not* punching). Without enough `idle`, the model hallucinates
punches constantly.

### Balance matters

If `jab` has 400 samples and `uppercut` has 15, the model will basically ignore
uppercuts. `train.py` applies inverse-frequency **class weights** to compensate,
but the real fix is collecting more of the rare classes. `dataset_stats.py`
warns you about imbalance.

---

## Full workflow

```bash
cd lstm_punch
pip install -r requirements.txt
```

### Option A — build the dataset from fight footage (recommended)

```bash
# 1. Put a fight video in data/raw_videos/  (e.g. ../morrell_vs_za.mp4 → copy it in)
cp ../morrell_vs_za.mp4 data/raw_videos/

# 2. Open the labeling UI. It runs pose+tracking over the video, then lets you
#    scrub and tag punches. Pause at the MOMENT OF IMPACT, press the class key.
python label_video.py --video data/raw_videos/morrell_vs_za.mp4
#    Controls:  space=play  a/d=±1f  ,/.=±10f  [/]=±1s  TAB=switch boxer
#               0-6=save sequence as that class   u=undo   q=quit
#    Do this across several fights for variety.

# 3. Check what you've collected
python dataset_stats.py

# 4. Train
python train.py --epochs 50            # add --device mps on Apple Silicon

# 5. See where it's strong/weak
python evaluate.py                     # confusion matrix on the held-out test set

# 6. Run it
python predict.py --source data/raw_videos/morrell_vs_za.mp4
```

### Option B — quick dataset from your webcam

```bash
python record.py                       # press 0-6 to record an action, q to quit
python dataset_stats.py
python train.py --epochs 50
python predict.py                      # webcam
```

You can mix both — webcam and video sequences land in the same `data/sequences/`.

---

## Tips for good training data

- **Pause at impact.** In `label_video.py`, the saved window is *centered* on
  the current frame, so pausing at the punch's peak captures wind-up → impact →
  retraction. Pausing too early/late chops the motion.
- **Variety beats volume.** Different fighters, stances, angles, distances,
  speeds. 100 varied jabs > 400 identical ones.
- **Label both boxers.** Use `TAB` to switch the active tracked boxer; tag the
  one actually throwing.
- **Be generous with `idle`.** Scrub to quiet moments (guard up, circling) and
  save them as class 0. This is the single biggest lever on real-world accuracy.
- **Don't label ambiguous motion.** Half-jab/half-feint? Skip it. Clean
  examples teach faster than noisy ones.

---

## Changing the action set

Edit `CLASSES` in `config.py` — everything (record, label, train, evaluate,
predict) reads from there. If you add a class, also `mkdir data/sequences/<name>`
(or just call `python -c "import config; config.ensure_dirs()"`).

If you only care about punches (not defense), trim it to:
`CLASSES = ["idle", "jab", "cross", "hook", "uppercut"]`.

---

## Where this fits with the rest of the project

`../detect_boxers.py` finds and tracks **where** the boxers are.
This module classifies **what** they're doing. Combining them — run the LSTM on
each tracked boxer and overlay the action on its bounding box — gives a
per-boxer action timeline for a whole fight. (Not wired up yet; ask if you want
that integration.)
