# STATUS

_Read first, update last._

**Phase:** 1 Baseline (setup done, baseline training not yet run)

**Last result (2026-12-17):**
- Repo scaffold, `rules.py`, auto hardware profile (`hardware.py`), 23 passing unit tests.
- Dataset: Ultralytics Construction-PPE (CC BY 4.0), remapped to 3 classes. 800 train / 200 val images; val has 481 person, 294 helmet, 340 vest boxes.
- CPU smoke test (2 epochs, 10% of train, 320 px) ran end to end: mAP@50 0.155. This only proves the pipeline works; it is not a baseline.

**Next step (current laptop now, RTX 4050 laptop later; settings adapt automatically):**
1. `pip install -r requirements.txt`, then `python src/hardware.py` to see what the laptop has and the settings it will use.
2. `python src/prepare_data.py`, then `python src/train.py --smoke`. Check the per-epoch time: if a full run would take over 1 hour (likely on CPU), decide before starting `python src/train.py`.
3. Copy numbers from `runs/detect/phase1_baseline_n/metrics.json` into `reports/phase_1.md`.
4. `python src/infer_live.py --weights runs/detect/phase1_baseline_n/weights/best.pt`, note FPS and the top 3 failure types.

**Next phase prompt:** [prompts/PHASE_2.md](prompts/PHASE_2.md)

**Open questions:** none.
