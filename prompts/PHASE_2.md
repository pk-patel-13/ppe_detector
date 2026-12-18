# Phase 2 prompt: My data

Paste after MASTER_PROMPT.md. Phase 1 must be done first: baseline `best.pt` trained and the metrics in `reports/phase_1.md`.

---

We're on **Phase 2: My data**. Read `STATUS.md` and `reports/phase_1.md` first.

## Goal
Measure the Phase 1 model on MY footage, then make it better. Exit criteria: mAP@50 on my frozen own test set is measured, improved against the baseline, and every change has a reason.

## Constraints
- Low cost and low energy. Use the current laptop's webcam, no new hardware and no paid tools or cloud. Prefer the smallest change that moves the metric.
- The core design doesn't change: 3 classes (`person`, `helmet`, `vest`), rules in code.
- Ask me before adding a dependency (labeling tool included), before spending more than 1 hour of GPU or CPU training time, and before changing the core design.
- Never commit images, labels or weights. Commit only scripts, configs, manifests (file lists + SHA-256) and reports.

## Steps

### 1. Capture (`src/capture.py`)
- Record from the webcam and save only a few frames per second (default 2 FPS, set in config), at 640 px or more on the long side.
- Clean-data gate, all thresholds in `configs/capture.yaml`:
  - blur: reject if the variance of the Laplacian is below the threshold;
  - exposure: reject frames that are too dark or blown out (mean brightness and clipped-pixel share);
  - near-duplicates: reject if a perceptual hash is within N bits of the last kept frame.
- Log the kept and rejected counts, with the reason for each rejection.
- Write to `data/raw/own/<session_id>/`, plus a `session.json` with the date, lighting, location and notes.
- Target about 300 kept frames over at least 4 sessions with different lighting, clothing, distance, angles, 1 to 3 people, and partial occlusion.
- Include hard cases on purpose: a helmet held in the hand or sitting on a table, yellow or orange clothes that aren't vests, a cap or hood instead of a helmet, and a vest carried rather than worn. Make about 30% of the people non-compliant.

### 2. Split before labeling (`src/split_own.py`)
- Split by session, not by frame, so near-identical frames never land on both sides.
- Freeze about 100 frames as `data/test_own/`, from sessions that are never used for training. Write `configs/test_own_manifest.txt` (file + SHA-256) and commit it. The test set is never trained on, tuned on or looked at during error fixing.
- The remaining ~200 frames go to `data/labeled/own/` (train/val 85/15, also by session).

### 3. Label (cheapest path first)
- Pre-label with the Phase 1 model (`src/prelabel.py`, which writes YOLO txt), then correct by hand. Fixing boxes is about 3 times faster than drawing them.
- Propose a labeling tool with license, install size and source before installing it. The default proposal is Label Studio from PyPI, used locally only. FiftyOne (already vetted) is for browsing and spotting label errors, not for drawing boxes.
- Labeling rules, written into `docs/LABELING.md`:
  - `person` covers the whole visible body;
  - `helmet` is a hard hat, worn or not;
  - `vest` is a high-visibility vest, worn or not;
  - when in doubt, a partly visible item gets a box if at least 50% of it shows.
- Label the frozen test set with the same rules, by hand, without pre-labels.
- QA: re-check 10% of the frames, and report the number of boxes changed.

### 4. Baseline on my data (no training yet)
- `src/eval.py`: evaluate Phase 1 `best.pt` on `data/test_own/` and report mAP@50, mAP@50-95, P and R, per class.
- Error analysis: sort the false positives and false negatives into types (small, occluded, lookalike color, lighting, pose) with counts and example file names.

### 5. Retrain, one change per experiment
- Exp A: fine-tune from Phase 1 `best.pt` on the public data plus my labeled train frames, about 30 epochs, using the same hardware auto-profile.
- Then add only what the error analysis justifies, one at a time. Examples: oversample my frames, add the hard negatives, change an augmentation, or use imgsz 640 vs 512 for speed. Try the s model only if the n model plateaus below 0.85 and FPS has headroom.
- Smoke test (2 epochs) before every long run. Log the epochs, minutes and device for each one.

### 6. Rules check on my data
- Measure the per-person compliance accuracy of `rules.py` on the own test set (a small script). Adjust `configs/rules.yaml` only on the train/val frames, never on the test set.

## Deliverables
- `src/capture.py`, `src/split_own.py`, `src/prelabel.py`, `src/eval.py`, `configs/capture.yaml`, `configs/test_own_manifest.txt`, `docs/LABELING.md`, with tests for the clean-data gate and the split logic.
- `reports/phase_2.md`, following the master prompt's report format, with a metrics table covering the Phase 1 model on my test set vs each experiment.
- `docs/ARCHITECTURE.md` updated with the capture → gate → split → label → train flow.
- `STATUS.md` updated last.

## Done when
mAP@50 on `data/test_own/` is measured for the baseline and improved by Exp A or later, every experiment is logged with its reason, and the top 3 remaining failure types are listed for Phase 3.
