# PPE Safety Detector

Real-time detector that watches a camera, finds each person, checks for a **hard hat** and a **safety vest**, and (from Phase 3) raises an alert with a timestamped log and snapshot when someone is missing gear for more than about 0.5 s.

**Status:** Phase 1 (baseline). See [STATUS.md](STATUS.md) for the current step and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

## Design in one paragraph

A fine-tuned Ultralytics YOLO (n or s, 640 px) detects only what is present: `person`, `helmet`, `vest`. Compliance is decided in code ([src/rules.py](src/rules.py)): a helmet counts if its centre is in the top third of a person box, a vest if its centre is in the torso band. Thresholds live in [configs/rules.yaml](configs/rules.yaml). Missing a class is never something the model predicts, which keeps the model simple and the rules auditable.

## Targets (definition of done)

| Target | Bar |
|---|---|
| Accuracy | mAP@50 ≥ 0.85 on my own held-out footage |
| Speed | ≥ 20 FPS live on a laptop |
| Trust | 0 false alarms on a 2-minute clean clip |
| Shipped | ONNX export, README, demo video |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                              # unit tests
python src/hardware.py                              # what this machine has + recommended settings

python src/prepare_data.py                          # download + verify + remap dataset (~650 MB)
python src/train.py --smoke                         # 2-epoch pipeline check (~1 min)
python src/train.py                                 # Phase 1 baseline run
python src/infer_live.py --weights runs/detect/phase1_baseline_n/weights/best.pt
```

Every script supports `--help`. Device, batch size, worker count and half precision are picked automatically from the hardware (NVIDIA CUDA, Apple MPS or CPU); see [configs/hardware.yaml](configs/hardware.yaml). The live demo caps FPS at 25 and, on CPU, runs the detector on every 2nd frame to save power.

> **GPU note:** on Linux, `torch` from PyPI includes CUDA. On Windows, the PyPI `torch` wheel is CPU-only; check with `python -c "import torch; print(torch.cuda.is_available())"` before a long run.

## Layout

```
configs/   data.yaml, prepare_data.yaml, train.yaml, rules.yaml, hardware.yaml
src/       prepare_data.py, train.py, infer_live.py, rules.py, hardware.py
tests/     unit tests for rules.py and hardware.py
reports/   phase_N.md, FINAL_REPORT.md
docs/      ARCHITECTURE.md
data/ runs/   (gitignored: datasets, training runs, weights)
```

## Data and licenses

- **Baseline dataset:** Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: only the `Person`, `helmet` and `vest` boxes are kept and renumbered to 3 classes. The dataset is downloaded by `src/prepare_data.py` and not redistributed here.
- **Ultralytics** is AGPL-3.0: fine for open-source and portfolio use; a closed commercial product would need an Ultralytics enterprise license.
- No data, weights, keys or tokens are committed.

## Out of scope (v1)

Face or identity recognition (never), multiple cameras, gloves or goggles, cloud deployment.
