# Phase 1: Baseline

_Status: setup done; baseline training run pending on the GPU laptop. Cells marked TBD get filled from `runs/detect/phase1_baseline_n/metrics.json`._

## 1. Summary

Pipeline built: public dataset is downloaded, hash-checked and reduced to `person`/`helmet`/`vest`; a pretrained YOLO26n is fine-tuned by one command; compliance rules are unit-tested. A CPU smoke test proved the whole chain runs. Baseline numbers come from the first full GPU run.

## 2. Metrics

Evaluated on the Construction-PPE val split (200 images). The project bar (mAP@50 ≥ 0.85) applies to my own footage in Phase 2, not to this split.

| Run | Model | Epochs | imgsz | mAP@50 | mAP@50-95 | P | R | helmet AP50 | vest AP50 | person AP50 | FPS (live) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke (CPU, 10% train) | yolo26n | 2 | 320 | 0.155 | 0.043 | 0.856 | 0.123 | 0.000 | 0.056 | 0.407 | n/a |
| phase1_baseline_n | yolo26n | ≤100 | 640 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

The smoke row is a pipeline check only (2 epochs on 80 images), so its numbers mean nothing about model quality.

## 3. What failed and why

TBD after the baseline run and live test. List the top 3 failure types with example images, e.g. small or distant helmets, vests confused with orange/yellow clothing, people cut off at the frame edge.

## 4. Decisions

| Decision | Reasoning |
|---|---|
| **Dataset: Ultralytics Construction-PPE** (1,000 images, 800/200) | Has all three classes we need with clean YOLO labels, CC BY 4.0 (redistribution and modification allowed with attribution), served from Ultralytics' own GitHub release with SHA-256 per image. Rejected: SHWD and Hard Hat Workers (no vest class), CHV (license unclear). |
| **Keep only `Person`, `helmet`, `vest`; drop `no_*` and other classes** | Core design: the model detects only what is present, rules decide compliance. 8 train images end up with no boxes and stay in as background images. |
| **YOLO26n @ 640 as the first model** | Smallest current Ultralytics detector, so the ≥ 20 FPS target is safest; try `s` only if accuracy is the bottleneck. |
| **`patience: 20`, `epochs: 100`** | Early stopping caps GPU time on a 1k-image dataset. |
| **Path pinned to absolute in train.py** | Ultralytics resolves relative dataset paths against a global settings folder; pinning keeps runs reproducible. |
| **Auto hardware profile (`src/hardware.py`)** | Same config runs on the current laptop and the RTX 4050 laptop. Cheapest setup first: n model, AMP/FP16 on NVIDIA only, batch by VRAM, live FPS capped at 25, detector every 2nd frame on CPU. |
| **Helmet tolerance above person box (0.1 of height)** | Tight person boxes often cut through the helmet, which would push its centre above the box top. Configurable and unit-tested. |

### Dataset facts (after remap)

| Split | Images | Background | person | helmet | vest |
|---|---|---|---|---|---|
| train | 800 | 8 | 1,962 | 1,282 | 1,476 |
| val | 200 | 0 | 481 | 294 | 340 |

Note from the dataset card: it mixes human-collected and generated images. Expect a domain gap to my webcam footage.

## 5. Work count

- Files created: 19 (src ×5, configs ×5, tests ×2, docs/reports/README/STATUS/MASTER_PROMPT, .gitignore, requirements.txt, pytest.ini)
- Unit tests: 23 (15 rules + 8 hardware, all pass)
- Experiments: 1 smoke run (CPU, 0.5 min); baseline run TBD
- Images labeled: 0 (public data)
- Epochs: 2 (smoke)
- GPU time: 0

## 6. Next step

Run the baseline on the GPU laptop (see STATUS.md), fill the TBD cells, record live FPS and the top 3 failure types, then start Phase 2 (own ~200 labeled frames + frozen ~100-frame test set).
