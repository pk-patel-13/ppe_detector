# PPE Safety Detector

Real-time detector that watches a camera, finds each person, checks for a **hard hat** and a **safety vest**, and (from Phase 3) raises an alert with a timestamped log and snapshot when someone is missing gear for more than about 0.5 s.

**Status:** Phase 2 (own data). See [STATUS.md](STATUS.md) for the current step and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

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

`requirements.txt` is pinned for Windows, Python 3.13 and an NVIDIA GPU (CUDA 13.0 build of torch). The two torch wheels are not on PyPI, so the install has two steps:

```powershell
py -V:3.13 -m venv .venv
.\.venv\Scripts\activate
# 1. torch + torchvision CUDA builds from the PyTorch index (the only two packages not from PyPI)
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
# 2. everything else from PyPI
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple -r requirements.txt
$env:YOLO_AUTOINSTALL = "false"                     # stop ultralytics installing packages at runtime
```

```bash
pytest                                              # unit tests
python src/hardware.py                              # what this machine has + recommended settings

python src/prepare_data.py                          # download + verify + remap dataset (~650 MB)
python src/train.py --smoke                         # 2-epoch pipeline check (~1 min)
python src/train.py                                 # Phase 1 baseline run
python src/infer_live.py --weights runs/detect/phase1_baseline_n/weights/best.pt
```

Every script supports `--help`. Device, batch size, worker count and half precision are picked automatically from the hardware (NVIDIA CUDA, Apple MPS or CPU); see [configs/hardware.yaml](configs/hardware.yaml). The live demo caps FPS at 25 and, on CPU, runs the detector on every 2nd frame to save power.

> **GPU note:** on Windows, the PyPI `torch` wheel is CPU-only, which is why step 1 uses the PyTorch index. On another OS or a machine without an NVIDIA GPU, remove the two `+cu130` lines from `requirements.txt` and let pip resolve torch from PyPI. Check with `python src/hardware.py` before a long run.

## Own data (Phase 2)

```bash
python src/capture.py --lighting "daylight" --location "home office" --notes "2 people, one without vest"
python src/split_own.py --dry-run                   # show the by-session plan
python src/split_own.py                             # freeze the test set, write SHA-256 manifests
python src/label_tool.py --images data/test_own/images               # test set: label by hand
python src/prelabel.py --weights runs/detect/phase1_baseline_n/weights/best.pt
python src/label_tool.py --images data/labeled/own/images/train      # correct the pre-labels (then .../val)
python src/label_tool.py --images data/test_own/images --qa 0.1      # re-check 10%, count changed boxes

python src/eval.py --weights runs/detect/phase1_baseline_n/weights/best.pt --data configs/data_own_test.yaml --split test
python src/error_analysis.py --weights runs/detect/phase1_baseline_n/weights/best.pt --data configs/data_own_test.yaml --split test --out runs/errors_own_test
python src/train.py --config configs/train_exp_a.yaml --smoke        # Exp A: public + own train frames
python src/rules_check.py --init                                     # then --annotate, then run it
```

Record at least 3 sessions before splitting (4 or more is the plan); whole sessions go to one side so near-identical frames never sit in both train and test. Labeling rules are in [docs/LABELING.md](docs/LABELING.md). The capture gate (blur, exposure, near-duplicate) and the split are configured in [configs/capture.yaml](configs/capture.yaml). Labeling uses the project's own small OpenCV tool, so no extra package is needed.

## Layout

```
configs/   data.yaml, prepare_data.yaml, train.yaml, rules.yaml, hardware.yaml,
           capture.yaml, analysis.yaml, data_own_test.yaml, data_exp_a.yaml, train_exp_a.yaml
src/       prepare_data.py, train.py, infer_live.py, rules.py, hardware.py,
           capture.py, split_own.py, prelabel.py, label_tool.py, eval.py, error_analysis.py, rules_check.py
tests/     unit tests for the rules, hardware profile, capture gate, split, label tool and rules check
reports/   phase_N.md, FINAL_REPORT.md
docs/      ARCHITECTURE.md, LABELING.md
data/ runs/   (gitignored: datasets, training runs, weights)
```

## Data and licenses

- **Baseline dataset:** Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: only the `Person`, `helmet` and `vest` boxes are kept and renumbered to 3 classes. The dataset is downloaded by `src/prepare_data.py` and not redistributed here.
- **Ultralytics** is AGPL-3.0: fine for open-source and portfolio use; a closed commercial product would need an Ultralytics enterprise license.
- No data, weights, keys or tokens are committed. Images and video are gitignored everywhere, because own frames show people.

## Out of scope (v1)

Face or identity recognition (never), multiple cameras, gloves or goggles, cloud deployment.
