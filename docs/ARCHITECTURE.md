# Architecture

_Last updated: Phase 2 tooling (own data not yet recorded)._

## System diagram

```mermaid
flowchart LR
    subgraph Offline["Offline (Phase 1-2)"]
        A[Construction-PPE zip<br/>GitHub release] -->|prepare_data.py<br/>SHA-256 check, keep 3 classes| B[(data/ppe3<br/>YOLO format)]
        B -->|train.py<br/>fine-tune YOLO26n @640| C[best.pt + metrics.json]
        W[Webcam] -->|capture.py<br/>2 FPS + clean-data gate| S[(data/raw/own/session)]
        S -->|split_own.py<br/>by session, SHA-256 manifest| T[(data/test_own<br/>frozen, hand-labeled)]
        S -->|split_own.py| O[(data/labeled/own<br/>train + val)]
        C -.->|prelabel.py| O
        O -->|label_tool.py<br/>correct by hand| O
        O -->|train.py<br/>Exp A: public + own| C
        C -->|eval.py, error_analysis.py,<br/>rules_check.py| T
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

Solid lines exist now; dotted lines are Phase 3 (the dotted pre-label arrow just means the boxes are suggestions).

## Data flow

1. `prepare_data.py` downloads the dataset zip from Ultralytics' GitHub release (URL allow-listed), extracts it with a path-traversal check, verifies every image against `manifest.jsonl` SHA-256, keeps only `Person`/`helmet`/`vest` boxes, renumbers them to `0 person, 1 helmet, 2 vest`, and writes `data/ppe3/`.
2. `train.py` pins the dataset path to an absolute path (so Ultralytics' global `datasets_dir` is never used), fine-tunes the pretrained COCO checkpoint, and writes `runs/detect/<name>/metrics.json` with mAP@50, mAP@50-95, P, R, per-class mAP@50 and speed.
3. `hardware.py` picks the device and settings (CUDA GPU, else Apple MPS, else CPU) for both training and live inference.
4. `infer_live.py` runs the trained model on a camera or video, converts detections to `rules.Box`, calls `rules.evaluate_frame`, and draws green (compliant) or red (missing gear) person boxes with an FPS counter.

### Own data (Phase 2): capture, gate, split, label, train

5. `capture.py` reads the webcam and checks about 2 frames per second. Each session first calibrates the blur threshold for 10 seconds (half the median score, measured on the person box when the Phase 1 model finds a person). A frame is then rejected if it is blurred (variance of the Laplacian below that threshold), too dark, blown out or clipped (mean brightness and clipped-pixel share), or within a few bits of the last kept frame (64-bit difference hash). Kept frames go to `data/raw/own/<session_id>/`; `frames.csv` logs the metrics and the reason for every checked frame, and `session.json` holds the date, lighting, location, notes and counts.
6. `split_own.py` runs before labeling and assigns whole sessions: the group closest to 100 frames becomes the frozen test set, and of the rest the group closest to 15% becomes val. It copies the images and writes SHA-256 manifests to `configs/`. Once the test manifest exists it refuses to split again without `--force`; `--verify` checks the test images against the manifest.
7. Labeling follows `docs/LABELING.md`. The test set is labeled by hand in `label_tool.py`. Train and val frames are pre-labeled by `prelabel.py` (which refuses the test folder) and then corrected in `label_tool.py`. `label_tool.py --qa 0.1` re-checks a fixed random 10% and counts the boxes changed.
8. `eval.py` scores a model on any dataset yaml and split; `error_analysis.py` lists false positives and false negatives with size buckets and saves annotated images for sorting the other error types by hand.
9. Exp A (`configs/train_exp_a.yaml`) continues from the baseline on public plus own train frames, with the same hardware auto-profile.
10. `rules_check.py` measures per-person compliance accuracy of `rules.py` on the test set against a hand-filled CSV (`data/test_own/compliance.csv`: frame, person, box, helmet worn, vest worn), once on the hand labels and once on model predictions.

## Modules

| Module | Role | Inputs | Outputs |
|---|---|---|---|
| `src/prepare_data.py` | Fetch, verify and convert the public dataset | `configs/prepare_data.yaml`, `configs/data.yaml` | `data/raw/`, `data/ppe3/`, per-class counts |
| `src/train.py` | Fine-tune and record metrics | `configs/train.yaml`, `configs/data.yaml`, CLI overrides | `runs/detect/<name>/weights/best.pt`, `metrics.json` |
| `src/hardware.py` | Detect CUDA / MPS / CPU and recommend the cheapest settings that meet the targets | torch, `configs/hardware.yaml` | `Hardware`, `Profile` (device, batch, workers, AMP, half, FPS cap, detect-every) |
| `src/rules.py` | Decide compliance per person from boxes | list of `Box`, `RulesConfig` (`configs/rules.yaml`) | list of `PersonStatus` (`has_helmet`, `has_vest`, `missing`) |
| `src/infer_live.py` | Live demo and FPS check | weights, camera index or video path | on-screen overlay, final FPS |
| `src/capture.py` | Record own frames through the clean-data gate | webcam, `configs/capture.yaml`, `--lighting`, `--location` | `data/raw/own/<session>/` frames, `frames.csv`, `session.json` |
| `src/split_own.py` | Split sessions into frozen test, val and train | `data/raw/own/`, `configs/capture.yaml` | `data/test_own/`, `data/labeled/own/`, `configs/test_own_manifest.txt`, `configs/own_trainval_manifest.txt` |
| `src/prelabel.py` | Write model boxes as YOLO txt for correction | weights, `data/labeled/own/images` | label files (never for the test set) |
| `src/label_tool.py` | Draw and correct boxes in an OpenCV window; QA re-check | image folder | YOLO txt files, `.reviewed` list, change counts |
| `src/eval.py` | Measure a model on a dataset split | weights, dataset yaml, split | overall and per-class mAP, P, R; optional JSON |
| `src/error_analysis.py` | Count and show false positives and negatives | weights, dataset yaml, `configs/analysis.yaml` | `errors.csv`, `summary.json`, annotated images |
| `src/rules_check.py` | Per-person compliance accuracy of the rules | test labels or weights, `compliance.csv`, `configs/rules.yaml` | counts and shares, list of wrong people |
| `tests/` | Unit tests for the rules, hardware profiles, capture gate, split, label tool logic and rules check | none | pytest result (63 tests) |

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

| `capture.yaml` | `capture.save_fps`, `min_long_side` | 2.0, 640 | A few frames per second is enough variety; 640 px matches the training size |
| `capture.yaml` | `gate.blur` | calibrate 10 s, threshold = 0.5 x median, floor 5 | The blur score depends on the scene (a plain wall scores about 23 to 65, a busy room hundreds), so a fixed threshold rejected every frame of a plain scene. `--blur-thresh` overrides |
| `capture.yaml` | `gate.blur.person_weights`, `min_region_px` | Phase 1 `best.pt`, 64 | Blur is measured on the largest person box when one is detected, else on the whole frame |
| `capture.yaml` | `gate.exposure` | mean 40 to 215, clipped share at most 0.25 | Rejects frames that are too dark or blown out |
| `capture.yaml` | `gate.duplicate` | 64-bit hash, within 5 bits = duplicate | Compared with the last kept frame |
| `capture.yaml` | `split.test_target_frames`, `val_share` | 100, 0.15 | From the Phase 2 plan |
| `analysis.yaml` | `conf`, `iou`, `small_px`, `medium_px` | 0.25, 0.5, 32, 96 | Ultralytics default confidence; COCO size buckets |

## Known limits

- **Gate thresholds are starting values.** The blur threshold is calibrated per session; the exposure and near-duplicate thresholds have only seen one static scene without a person.
- **The by-session split is coarse.** With few sessions the test set can land well off 100 frames and val well off 15%. One short session (about 30 frames) gives a val set of the right size.
- **The label tool and the rules-check window are untested by hand.** Their logic is unit-tested; mouse and key handling has not been tried on real frames.
- **Own frames show people.** They stay local under `data/`; images and video are gitignored everywhere, and nothing in the project recognises identity.

- **Rules assume upright people.** Crouching, lying or heavily cropped people can put the head outside the top third.
- **Shared items.** With overlapping people, one helmet or vest can satisfy both person boxes. Tracking in Phase 3 reduces the impact, but it is not solved.
- **Domain gap.** Construction-PPE mixes real and generated images of construction sites. Webcam footage of an indoor room will look different; Phase 2 measures and fixes this with my own labeled frames.
- **No temporal logic yet.** The Phase 1 demo judges each frame alone, so it flickers. N-frame smoothing and alerts are Phase 3.
- **CPU-only laptops.** Training works but is slow; ONNX/OpenVINO export for faster CPU inference needs an extra package and is a Phase 4 decision.
- **Validation split only.** The public dataset has train and val, no test split. Phase 1 numbers are on its val split; the real bar is my own frozen test set (Phase 2).
