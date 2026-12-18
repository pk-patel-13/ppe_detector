"""Validate a weights file on a dataset split and report detection metrics.

Example:
    python src/eval.py --weights runs/detect/phase1_baseline_n/weights/best.pt
    python src/eval.py --weights runs/detect/phase1_baseline_n/weights/best.pt --data configs/data_own_test.yaml --split test --out reports/phase_2_baseline_own_test.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = "configs/data.yaml"
DEFAULT_SPLIT = "val"
TRAIN_CONFIG = "configs/train.yaml"  # --imgsz defaults to the training image size
RUNS_DIR = "runs"
RUN_NAME = "eval"


def resolve_path(path: str) -> Path:
    """Return an absolute path; relative paths are taken from the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def default_imgsz() -> int:
    """Return train.imgsz from configs/train.yaml, so eval uses the training image size."""
    import yaml

    path = ROOT / TRAIN_CONFIG
    try:
        return int(yaml.safe_load(path.read_text(encoding="utf-8"))["train"]["imgsz"])
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise SystemExit(f"Could not read imgsz from {path}: {err!r}. Pass --imgsz.") from err


def evaluate(weights: Path, data: Path, split: str, imgsz: int, device: str | None) -> dict[str, Any]:
    """Run Ultralytics validation and return overall, per-class and speed metrics.

    Args:
        weights: Model weights file (.pt or an exported model).
        data: Dataset yaml.
        split: Dataset split to evaluate, "val" or "test".
        imgsz: Inference image size.
        device: Ultralytics device string ("0", "cpu"), or None to auto-select.

    Returns:
        A JSON-serialisable dict with keys overall, per_class and speed_ms_per_img.
    """
    # Stop ultralytics from pip-installing packages at runtime; dependencies need approval.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    # A relative `path:` in the dataset yaml resolves from the CWD.
    os.chdir(ROOT)
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        split=split,
        imgsz=imgsz,
        device=device,
        plots=False,
        project=str(ROOT / RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
    )
    box = metrics.box
    per_class = {}
    for i, class_id in enumerate(box.ap_class_index):
        precision, recall, map50, map50_95 = box.class_result(i)
        per_class[metrics.names[int(class_id)]] = {
            "map50": float(map50),
            "map50_95": float(map50_95),
            "precision": float(precision),
            "recall": float(recall),
        }
    return {
        "weights": str(weights),
        "data": str(data),
        "split": split,
        "imgsz": imgsz,
        "overall": {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "precision": float(box.mp),
            "recall": float(box.mr),
        },
        "per_class": per_class,
        "speed_ms_per_img": {k: float(v) for k, v in metrics.speed.items()},
    }


def format_table(result: dict[str, Any]) -> str:
    """Format the metrics dict from evaluate() as a plain-text table."""
    rows = {"all": result["overall"], **result["per_class"]}
    width = max(len(name) for name in rows)
    lines = [f"{'class':<{width}}  {'mAP50':>7}  {'mAP50-95':>8}  {'P':>7}  {'R':>7}"]
    for name, m in rows.items():
        lines.append(
            f"{name:<{width}}  {m['map50']:>7.3f}  {m['map50_95']:>8.3f}  {m['precision']:>7.3f}  {m['recall']:>7.3f}"
        )
    lines.append(f"inference: {result['speed_ms_per_img'].get('inference', float('nan')):.1f} ms/img")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate a weights file on a dataset split and print mAP, precision, recall and speed."
    )
    parser.add_argument("--weights", required=True, help="path to the weights file, e.g. runs/detect/phase1_baseline_n/weights/best.pt")
    parser.add_argument("--data", default=DEFAULT_DATA, help=f"dataset yaml (default: {DEFAULT_DATA})")
    parser.add_argument("--split", choices=["val", "test"], default=DEFAULT_SPLIT, help="split to evaluate")
    parser.add_argument("--imgsz", type=int, default=None,
                        help=f"inference image size (default: train.imgsz from {TRAIN_CONFIG})")
    parser.add_argument("--device", default=None, help='device, e.g. "0" or "cpu" (default: auto)')
    parser.add_argument("--out", default=None, help="optional path to write the metrics as JSON")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    weights = resolve_path(args.weights)
    data = resolve_path(args.data)
    # Checked here so a missing file is an error instead of an Ultralytics download.
    for path in (weights, data):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")

    imgsz = args.imgsz if args.imgsz is not None else default_imgsz()
    result = evaluate(weights, data, args.split, imgsz, args.device)
    print(format_table(result))
    if args.out:
        out = resolve_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
