# Architecture

_Last updated: Phase 1 (baseline setup)._

## System diagram

```mermaid
flowchart LR
    subgraph Offline["Offline (Phase 1-2)"]
        A[Construction-PPE zip<br/>GitHub release] -->|prepare_data.py<br/>SHA-256 check, keep 3 classes| B[(data/ppe3<br/>YOLO format)]
        B -->|train.py<br/>fine-tune YOLO26n @640| C[best.pt + metrics.json]
    end
    subgraph Live["Live (Phase 1 demo, full app in Phase 3)"]
        D[Webcam / video] --> E[YOLO detector<br/>person, helmet, vest]
        E --> F[rules.py<br/>per-person helmet/vest check]
        F --> G[Overlay + FPS]
        F -.Phase 3.-> H[ByteTrack + N-frame smoothing]
        H -.-> I[Alert: CSV log + snapshot]
    end
    C --> E
```

Solid lines exist now; dotted lines are Phase 3.

## Data flow

1. `prepare_data.py` downloads the dataset zip from Ultralytics' GitHub release (URL allow-listed), extracts it with a path-traversal check, verifies every image against `manifest.jsonl` SHA-256, keeps only `Person`/`helmet`/`vest` boxes, renumbers them to `0 person, 1 helmet, 2 vest`, and writes `data/ppe3/`.
2. `train.py` pins the dataset path to an absolute path (so Ultralytics' global `datasets_dir` is never used), fine-tunes the pretrained COCO checkpoint, and writes `runs/detect/<name>/metrics.json` with mAP@50, mAP@50-95, P, R, per-class mAP@50 and speed.
3. `hardware.py` picks the device and settings (CUDA GPU, else Apple MPS, else CPU) for both training and live inference.
4. `infer_live.py` runs the trained model on a camera or video, converts detections to `rules.Box`, calls `rules.evaluate_frame`, and draws green (compliant) or red (missing gear) person boxes with an FPS counter.

## Modules

| Module | Role | Inputs | Outputs |
|---|---|---|---|
| `src/prepare_data.py` | Fetch, verify and convert the public dataset | `configs/prepare_data.yaml`, `configs/data.yaml` | `data/raw/`, `data/ppe3/`, per-class counts |
| `src/train.py` | Fine-tune and record metrics | `configs/train.yaml`, `configs/data.yaml`, CLI overrides | `runs/detect/<name>/weights/best.pt`, `metrics.json` |
| `src/hardware.py` | Detect CUDA / MPS / CPU and recommend the cheapest settings that meet the targets | torch, `configs/hardware.yaml` | `Hardware`, `Profile` (device, batch, workers, AMP, half, FPS cap, detect-every) |
| `src/rules.py` | Decide compliance per person from boxes | list of `Box`, `RulesConfig` (`configs/rules.yaml`) | list of `PersonStatus` (`has_helmet`, `has_vest`, `missing`) |
| `src/infer_live.py` | Live demo and FPS check | weights, camera index or video path | on-screen overlay, final FPS |
| `tests/test_rules.py`, `tests/test_hardware.py` | Unit tests for every rule edge and each hardware profile | none | pytest result |

## Config values

| File | Key | Value | Why |
|---|---|---|---|
| `rules.yaml` | `helmet_top_fraction` | 0.333 | Head sits in the top third of a standing person box |
| `rules.yaml` | `helmet_above_tolerance` | 0.1 | Helmets often stick out of a tight person box |
| `rules.yaml` | `vest_band_top` / `vest_band_bottom` | 0.2 / 0.75 | Torso band; excludes vests carried at knee height |
| `rules.yaml` | `min_conf` | person 0.4, helmet 0.35, vest 0.35 | Starting values; tune on own footage in Phase 2 |
| `rules.yaml` | `n_frames` | 15 | About 0.5 s at 30 FPS (used in Phase 3) |
| `train.yaml` | `model` | `yolo26n.pt` | Smallest current Ultralytics detector; FPS target first |
| `train.yaml` | `imgsz`, `epochs`, `patience`, `batch` | 640, 100, 20, 16 | Standard fine-tune; early stop saves GPU time |
| `train.yaml` | `seed`, `deterministic` | 0, true | Reproducible runs |
| `train.yaml` | `device`, `batch`, `workers`, `amp` | auto | Filled from the hardware profile so the same config runs on any laptop |
| `hardware.yaml` | `cuda.vram_batch` | 4 GB→8, 6 GB→16, 10 GB→32 | Largest batch that fits the n model at 640 |
| `hardware.yaml` | `cuda.amp`, `cuda.live_half` | true | Mixed precision / FP16 on NVIDIA: faster, less power, no accuracy cost |
| `hardware.yaml` | `live_fps_cap` | 25 | Target is 20 FPS; running flat out only burns power |
| `hardware.yaml` | `cpu.live_detect_every` | 2 | On CPU, detect every 2nd frame and reuse boxes; people barely move in 1/25 s |

## Known limits

- **Rules assume upright people.** Crouching, lying or heavily cropped people can put the head outside the top third.
- **Shared items.** With overlapping people, one helmet or vest can satisfy both person boxes. Tracking in Phase 3 reduces the impact, but it is not solved.
- **Domain gap.** Construction-PPE mixes real and generated images of construction sites. Webcam footage of an indoor room will look different; Phase 2 measures and fixes this with my own labeled frames.
- **No temporal logic yet.** The Phase 1 demo judges each frame alone, so it flickers. N-frame smoothing and alerts are Phase 3.
- **CPU-only laptops.** Training works but is slow; ONNX/OpenVINO export for faster CPU inference needs an extra package and is a Phase 4 decision.
- **Validation split only.** The public dataset has train and val, no test split. Phase 1 numbers are on its val split; the real bar is my own frozen test set (Phase 2).
