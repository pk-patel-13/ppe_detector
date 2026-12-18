"""List the false positives and false negatives of a model on a labeled split.

For every image the predictions are matched to the ground-truth boxes of the same class
(highest confidence first, IoU at or above the threshold). Unmatched ground truth is a false
negative (FN); an unmatched prediction is a false positive (FP). Each error gets a size bucket
from its box. Types that need eyes (occluded, lookalike colour, lighting, pose) are sorted by
hand from the annotated images this script saves.

Output in --out: errors.csv, summary.json and one annotated image per frame with errors
(green = ground truth, yellow = missed, red = false positive).

Example:
    python src/error_analysis.py --weights runs/detect/phase1_baseline_n/weights/best.pt --out runs/errors_public_val
    python src/error_analysis.py --weights runs/detect/phase1_baseline_n/weights/best.pt --data configs/data_own_test.yaml --split test --out runs/errors_own_test
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = "configs/data.yaml"
TRAIN_CONFIG = "configs/train.yaml"        # train.imgsz
ANALYSIS_CONFIG = "configs/analysis.yaml"  # conf, iou and size thresholds
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def iou(a: Box, b: Box) -> float:
    """Return the intersection over union of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def size_bucket(box: Box, small_px: float, medium_px: float) -> str:
    """Return small, medium or large from the square root of the box area in pixels."""
    side = ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5
    return "small" if side < small_px else "medium" if side < medium_px else "large"


def match(gt: list[tuple[int, Box]], pred: list[tuple[int, float, Box]], iou_thr: float
          ) -> tuple[list[int], list[int]]:
    """Match predictions to ground truth of the same class.

    Args:
        gt: (class, box) per ground-truth box.
        pred: (class, confidence, box) per prediction.
        iou_thr: Minimum IoU for a match.

    Returns:
        (indices of unmatched ground truth = FN, indices of unmatched predictions = FP).
    """
    free = set(range(len(gt)))
    false_pos = []
    for p in sorted(range(len(pred)), key=lambda i: -pred[i][1]):
        cls, _, box = pred[p]
        best = max((g for g in free if gt[g][0] == cls), key=lambda g: iou(gt[g][1], box), default=None)
        if best is not None and iou(gt[best][1], box) >= iou_thr:
            free.remove(best)
        else:
            false_pos.append(p)
    return sorted(free), sorted(false_pos)


def read_gt(label_file: Path, width: int, height: int) -> list[tuple[int, Box]]:
    """Read a YOLO label file as (class, pixel box) rows; a missing file means no boxes."""
    if not label_file.is_file():
        return []
    rows = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cls, cx, cy, w, h = (float(v) for v in line.split()[:5])
            rows.append((int(cls), ((cx - w / 2) * width, (cy - h / 2) * height,
                                    (cx + w / 2) * width, (cy + h / 2) * height)))
    return rows


def label_path(image: Path) -> Path:
    """Return the label file for an image: the last 'images' folder in the path becomes 'labels'."""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def analyse(weights: Path, image_dir: Path, names: dict[int, str], cfg: dict[str, Any], conf: float,
            imgsz: int, device: str | None, out: Path) -> dict[str, Any]:
    """Run the model over image_dir, write errors.csv and annotated images, return the summary."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    counts: Counter[str] = Counter()
    gt_total: Counter[str] = Counter()
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "error", "class", "size", "conf", "x1", "y1", "x2", "y2", "note"])
        for image in images:
            result = model.predict(str(image), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
            height, width = result.orig_shape
            gt = read_gt(label_path(image), width, height)
            pred = [(int(c), float(s), tuple(b)) for c, s, b in
                    zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
            for cls, _ in gt:
                gt_total[names[cls]] += 1
            fn, fp = match(gt, pred, float(cfg["iou"]))
            if not fn and not fp:
                continue
            frame = result.orig_img.copy()
            for cls, box in gt:
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 1)
            for g in fn:
                cls, box = gt[g]
                size = size_bucket(box, cfg["small_px"], cfg["medium_px"])
                counts[f"FN {names[cls]} {size}"] += 1
                writer.writerow([image.name, "FN", names[cls], size, "", *(f"{v:.0f}" for v in box), ""])
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 255), 2)
                cv2.putText(frame, f"MISS {names[cls]}", (int(box[0]), int(box[1]) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            for p in fp:
                cls, score, box = pred[p]
                size = size_bucket(box, cfg["small_px"], cfg["medium_px"])
                # A false positive sitting on a box of another class is a class mix-up.
                other = [names[c] for c, b in gt if c != cls and iou(b, box) >= float(cfg["iou"])]
                # One sitting loosely on a box of its own class is a duplicate or a badly placed box.
                same = any(c == cls and iou(b, box) >= float(cfg["loose_iou"]) for c, b in gt)
                note = f"on {other[0]}" if other else "loose or duplicate" if same else "background"
                counts[f"FP {names[cls]} {note}"] += 1
                writer.writerow([image.name, "FP", names[cls], size, f"{score:.2f}", *(f"{v:.0f}" for v in box), note])
                cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
                cv2.putText(frame, f"FP {names[cls]} {score:.2f}", (int(box[0]), int(box[3]) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imwrite(str(out / image.name), frame)
    summary = {"weights": str(weights), "images": len(images), "conf": conf, "iou": cfg["iou"],
               "gt_boxes": dict(gt_total), "errors": dict(counts.most_common())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="List false positives and false negatives of a model on a labeled split, with size buckets."
    )
    parser.add_argument("--weights", required=True, help="weights file, e.g. runs/detect/phase1_baseline_n/weights/best.pt")
    parser.add_argument("--data", default=DEFAULT_DATA, help=f"dataset yaml (default: {DEFAULT_DATA})")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val", help="split to analyse")
    parser.add_argument("--conf", type=float, default=None, help=f"confidence threshold (default: conf in {ANALYSIS_CONFIG})")
    parser.add_argument("--device", default=None, help='device, e.g. "0" or "cpu" (default: auto)')
    parser.add_argument("--out", required=True, help="output folder, e.g. runs/errors_own_test")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    import yaml

    args = parse_args()

    def resolve(path: str) -> Path:
        return Path(path) if Path(path).is_absolute() else ROOT / path

    data = yaml.safe_load(resolve(args.data).read_text(encoding="utf-8"))
    imgsz = int(yaml.safe_load((ROOT / TRAIN_CONFIG).read_text(encoding="utf-8"))["train"]["imgsz"])
    analysis_cfg = yaml.safe_load((ROOT / ANALYSIS_CONFIG).read_text(encoding="utf-8"))
    split_dir = data[args.split]
    if not isinstance(split_dir, str):
        raise SystemExit(f"'{args.split}' in {args.data} is a list; point --data at a yaml with one folder per split.")
    image_dir = resolve(data["path"]) / split_dir
    weights = resolve(args.weights)
    for path in (weights, image_dir):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")
    conf = args.conf if args.conf is not None else float(analysis_cfg["conf"])
    summary = analyse(weights, image_dir, {int(k): v for k, v in data["names"].items()}, analysis_cfg,
                      conf, imgsz, args.device, resolve(args.out))
    print(f"{summary['images']} images, ground-truth boxes: {summary['gt_boxes']}")
    for name, count in summary["errors"].items():
        print(f"  {count:>4}  {name}")
    print(f"Details: {resolve(args.out)}")


if __name__ == "__main__":
    main()
