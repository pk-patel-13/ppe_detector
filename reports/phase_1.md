# Phase 1: Baseline

_Status: done on 2026-12-17, except that nobody has watched the live demo yet (see section 3)._

## 1. Summary

A pretrained YOLO26n fine-tuned on the public Construction-PPE data (3 classes) reaches **mAP@50 0.917** on the public val split after 100 epochs in 15 minutes on the laptop GPU (RTX 5060, 8 GB). The live pipeline runs at **32 FPS** uncapped, above the 20 FPS target. This number does not count toward the 0.85 bar, which is defined on own footage and measured in Phase 2.

## 2. Metrics

Evaluated on the Construction-PPE val split (200 images, 1,115 boxes), imgsz 640. The project bar (mAP@50 ≥ 0.85) applies to my own footage in Phase 2, not to this split.

| Run | Model | Epochs | imgsz | mAP@50 | mAP@50-95 | P | R | helmet AP50 | vest AP50 | person AP50 | FPS (live) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke (CPU, 10% train) | yolo26n | 2 | 320 | 0.155 | 0.043 | 0.856 | 0.123 | 0.000 | 0.056 | 0.407 | n/a |
| earlier local run (see note) | yolo26n | 50 | 640 | 0.905 | 0.736 | 0.963 | 0.852 | 0.851 | 0.917 | 0.947 | 30.2 (black image) |
| **phase1_baseline_n** | yolo26n | 100 | 640 | **0.917** | **0.746** | 0.961 | 0.858 | 0.871 | 0.936 | 0.946 | 32.3 uncapped, 24.8 with the 25 FPS cap |

- The `phase1_baseline_n` row is from `python src/train.py` with the committed config (batch 16, workers 4 and AMP from the hardware profile), re-scored with `src/eval.py`. `metrics.json` from the trainer gives the same mAP@50 (0.9166).
- The smoke row is a pipeline check only (2 epochs on 80 images).
- **Note on the earlier local run:** before this repository was cloned on the laptop, the same model and data were trained with a throwaway local script for 50 epochs. It is listed because it was the first real measurement; the repo run supersedes it. Its FPS was measured while the camera was switched off and sending a black placeholder image.
- FPS is from `src/infer_live.py --no-show` on 200 webcam frames (detector + rules, FP16). The scene had no people in it, so it is a pipeline speed, not a busy-scene speed.

## 3. What failed and why

Counted by `src/error_analysis.py` on the val split at confidence 0.25 and IoU 0.5 (`runs/errors_public_val/`, not committed): 127 boxes missed and 84 false positives out of 1,115 ground-truth boxes.

**Top 3 failure types**

1. **Small, distant helmets and vests are missed.** 57 of the 84 missed helmets and vests have a box side under 32 px (40 helmets, 17 vests). They come from wide shots of a whole site, where a helmet is a few pixels at 640. Examples: `source-560a65e44fe956bc3c118c607d5f8c05.jpg`, `source-93d9c238b1d6487376f089319bed5fc8.jpg`.
2. **False positives on background: 63** (25 helmet, 22 person, 16 vest). In the images looked at, these are a mix of person-shaped objects (posts, columns, equipment) and real but unlabeled or loosely labeled objects, which is label noise in a partly auto-annotated dataset. Only 3 images were inspected, so the split between the two causes is not measured. Examples: `source-560a65e44fe956bc3c118c607d5f8c05.jpg`, `source-150feca69395fa769adccdc8e157e935.jpg`.
3. **People missed or boxed twice at medium and large size:** 35 medium or large people missed and 10 loose or duplicate person boxes, mostly where people overlap or are partly hidden.

**Not yet examined:** failure types on live webcam footage. The live runs were headless speed tests; nobody watched the boxes. The first look at real webcam behaviour is the Phase 2 baseline on the own test set.

## 4. Decisions

| Decision | Reasoning |
|---|---|
| **Dataset: Ultralytics Construction-PPE** (1,000 images, 800/200) | Has all three classes we need with clean YOLO labels, CC BY 4.0 (redistribution and modification allowed with attribution), served from Ultralytics' own GitHub release with SHA-256 per image. Rejected: SHWD and Hard Hat Workers (no vest class), CHV (license unclear). |
| **Keep only `Person`, `helmet`, `vest`; drop `no_*` and other classes** | Core design: the model detects only what is present, rules decide compliance. 8 train images end up with no boxes and stay in as background images. |
| **YOLO26n @ 640 as the first model** | Smallest current Ultralytics detector, so the ≥ 20 FPS target is safest; try `s` only if accuracy is the bottleneck. |
| **`patience: 20`, `epochs: 100`** | Early stopping caps GPU time on a 1k-image dataset. It did not trigger: all 100 epochs ran, in 15 minutes. |
| **Path pinned to absolute in train.py** | Ultralytics resolves relative dataset paths against a global settings folder; pinning keeps runs reproducible. |
| **Auto hardware profile (`src/hardware.py`)** | Same config runs on any laptop. On this one it picked device 0, batch 16, 4 workers, AMP and FP16 live inference. |
| **Helmet tolerance above person box (0.1 of height)** | Tight person boxes often cut through the helmet, which would push its centre above the box top. Configurable and unit-tested. |
| **CUDA build of torch pinned in `requirements.txt`** | The RTX 5060 needs a CUDA 12.8+ build, and PyPI's Windows torch wheel is CPU-only. `torch 2.14.1+cu130` and `torchvision 0.29.1+cu130` come from the PyTorch index; everything else is pinned from PyPI (ultralytics 8.4.230). |
| **`YOLO_AUTOINSTALL=false`, `yolo settings sync=False`** | Stops Ultralytics from installing packages at runtime and from syncing to its platform. |

### Dataset facts (after remap)

| Split | Images | Background | person | helmet | vest |
|---|---|---|---|---|---|
| train | 800 | 8 | 1,962 | 1,282 | 1,476 |
| val | 200 | 0 | 481 | 294 | 340 |

Note from the dataset card: it mixes human-collected and generated images. Expect a domain gap to my webcam footage.

## 5. Work count

- Files created in Phase 1: 19 (src ×5, configs ×5, tests ×2, docs/reports/README/STATUS/MASTER_PROMPT, .gitignore, requirements.txt, pytest.ini)
- Unit tests in Phase 1: 23 (15 rules + 8 hardware, all pass)
- Experiments: CPU smoke run (0.5 min); earlier local run (50 epochs, 8 min GPU); `phase1_baseline_n` (100 epochs, 15.3 min GPU). One first attempt at `phase1_baseline_n` hung before finishing an epoch and was stopped and restarted; the cause was not found.
- Images labeled: 0 (public data)
- Epochs: 2 + 50 + 100
- GPU time: about 24 minutes in total

## 6. Next step

Phase 2: record own webcam sessions, split by session, label, measure this model on the frozen own test set, then Exp A. See STATUS.md.
