# STATUS

_Read first, update last._

**Phase:** 2 My data (tooling ready; own footage not yet recorded)

**Last result (2026-12-17):**
- Phase 1 baseline `phase1_baseline_n` (YOLO26n, 100 epochs, 15 min on the RTX 5060 laptop): **mAP@50 0.917**, mAP@50-95 0.746, P 0.961, R 0.858 on the public val split. Helmet is the weakest class (AP50 0.871). Live pipeline 32 FPS uncapped. Details in [reports/phase_1.md](reports/phase_1.md).
- Phase 2 tooling written: `capture.py`, `split_own.py`, `prelabel.py`, `label_tool.py`, `eval.py`, `error_analysis.py`, `rules_check.py`, Exp A configs, `docs/LABELING.md`. 63 unit tests pass.
- Capture blur gate fixed: a sharp plain-wall scene was rejected 389/389 as blur by the fixed threshold of 100 (real scores were about 23 to 65). The threshold is now calibrated per session (50% of the median over 10 s, floor 5), measured on the person box when a person is detected, shown live in the overlay, and `--blur-thresh` overrides it.
- Trial after the fix (`trial_blur_fix`): 0 of 169 frames rejected as blur (score about 53, threshold 26.6), but only 1 kept; the other 168 were near-duplicates because the scene was static with no person in it.
- Trial with a person in frame (`20261217_165518`): 20 kept, 17 near-duplicate, 0 blur, 0 exposure rejects out of 37; blur measured on the person box every frame (kept scores 30.5 to 57.5, threshold 19.3); kept frames differ by 6 to 21 hash bits, rejected by 0 to 5. Gate thresholds left unchanged.
- Nothing is measured on own footage yet.

**Next step:**
1. Done: trial with a person in frame (see above). Next is the real capture sessions.
2. Record at least 4 sessions, about 300 kept frames, with different lighting, clothing, distance and angles, 1 to 3 people, partial occlusion and the hard cases from [prompts/PHASE_2.md](prompts/PHASE_2.md). About 30% of people non-compliant. Make one session short (about 30 frames) so val lands near 15%.
3. `python src/split_own.py --dry-run`, then `python src/split_own.py`. Commit the two manifests it writes to `configs/`.
4. Label the test set by hand: `python src/label_tool.py --images data/test_own/images`.
5. `python src/prelabel.py --weights runs/detect/phase1_baseline_n/weights/best.pt`, then correct with `label_tool.py` on `data/labeled/own/images/train` and `.../val`. QA with `--qa 0.1`.
6. Baseline on own data: `eval.py` and `error_analysis.py` with `--data configs/data_own_test.yaml --split test`.
7. Exp A: `python src/train.py --config configs/train_exp_a.yaml --smoke`, then the full run; evaluate on the own test set. Further experiments one change at a time, as the error analysis justifies.
8. Rules check: `python src/rules_check.py --init`, `--annotate`, then with and without `--weights`.
9. Write `reports/phase_2.md`; update `docs/ARCHITECTURE.md` and this file.

**Environment on this laptop:** `.venv` on Python 3.13, torch 2.14.1+cu130, ultralytics 8.4.230 (install steps in the README). `YOLO_AUTOINSTALL=false` and `yolo settings sync=False` are set.

**Open questions and unverified points:**
- `label_tool.py` and the `rules_check.py --annotate` window are unit-tested for their logic but have not been tried by hand on real frames.
- The live demo has not been watched by a person, so Phase 1 has no live failure types yet; FPS was measured on a scene without people.
- The gate thresholds in `configs/capture.yaml` held up in one indoor trial; hard lighting (backlight, dim) is still untested.
- Label Studio could not be resolved from wheels on Windows (Python 3.13 and 3.12), so labeling uses the project's own `label_tool.py`.
- A first attempt at the baseline run hung before finishing an epoch; a restart ran normally. Cause unknown.
- A Phase 4 demo video would be blocked by `.gitignore` (all video is ignored because own frames show people); decide then how to ship it.

**Next phase prompt:** [prompts/PHASE_2.md](prompts/PHASE_2.md)
