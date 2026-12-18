"""Pre-label the own train/val frames with a trained model, as YOLO txt files to correct by hand.

Writes one "class cx cy w h" row per box (normalised) next to the images, in the matching
labels folder. Existing label files are never overwritten unless --force is given.
The frozen test set is refused: it is labeled by hand, without pre-labels.

Example:
    python src/prelabel.py --weights runs/detect/phase1_baseline_n/weights/best.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/capture.yaml"
TRAIN_CONFIG = "configs/train.yaml"
EXPECTED_NAMES = {0: "person", 1: "helmet", 2: "vest"}
IMAGE_SUFFIX = ".jpg"


def resolve_path(path: str) -> Path:
    """Return an absolute path; relative paths are taken from the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def label_path(image: Path) -> Path:
    """Return the label file for an image: the last 'images' folder in the path becomes 'labels'."""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def is_inside(path: Path, folder: Path) -> bool:
    """Return True if path is folder or lies below it."""
    return path.resolve() == folder.resolve() or folder.resolve() in path.resolve().parents


def prelabel(weights: Path, image_dir: Path, conf: float, imgsz: int, device: str | None, force: bool) -> tuple[int, int, int]:
    """Run the model over every image below image_dir and write YOLO label files.

    Returns:
        (label files written, files skipped because a label already existed, boxes written).
    """
    # Stop ultralytics from pip-installing packages at runtime; dependencies need approval.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if dict(model.names) != EXPECTED_NAMES:
        raise SystemExit(f"Model classes are {dict(model.names)}, expected {EXPECTED_NAMES}.")

    images = sorted(image_dir.rglob(f"*{IMAGE_SUFFIX}"))
    todo = [img for img in images if force or not label_path(img).exists()]
    written = boxes = 0
    for image in todo:
        result = model.predict(str(image), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        rows = [f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                for cls, (x, y, w, h) in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())]
        out = label_path(image)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        written += 1
        boxes += len(rows)
    return written, len(images) - len(todo), boxes


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Pre-label own train/val frames with a trained model (YOLO txt), to be corrected by hand."
    )
    parser.add_argument("--weights", required=True, help="trained weights, e.g. runs/detect/phase1_baseline_n/weights/best.pt")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config with split and prelabel sections (default: {DEFAULT_CONFIG})")
    parser.add_argument("--images", default=None, help="image folder (default: <split.own_dir>/images from the config)")
    parser.add_argument("--conf", type=float, default=None, help="confidence threshold (default: prelabel.conf from the config)")
    parser.add_argument("--device", default=None, help='device, e.g. "0" or "cpu" (default: auto)')
    parser.add_argument("--force", action="store_true", help="overwrite existing label files (this destroys hand corrections)")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    import yaml

    args = parse_args()
    cfg = yaml.safe_load(resolve_path(args.config).read_text(encoding="utf-8"))
    imgsz = int(yaml.safe_load((ROOT / TRAIN_CONFIG).read_text(encoding="utf-8"))["train"]["imgsz"])
    image_dir = resolve_path(args.images) if args.images else ROOT / cfg["split"]["own_dir"] / "images"
    weights = resolve_path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"File not found: {weights}")
    if not image_dir.is_dir():
        raise SystemExit(f"Folder not found: {image_dir}")
    if is_inside(image_dir, ROOT / cfg["split"]["test_dir"]):
        raise SystemExit("Refusing to pre-label the frozen test set; it is labeled by hand.")
    if "images" not in image_dir.parts:
        raise SystemExit(f"{image_dir} has no 'images' folder in its path, so the labels folder cannot be derived.")

    conf = args.conf if args.conf is not None else float(cfg["prelabel"]["conf"])
    written, skipped, boxes = prelabel(weights, image_dir, conf, imgsz, args.device, args.force)
    print(f"Wrote {written} label files ({boxes} boxes); skipped {skipped} that already had labels.")


if __name__ == "__main__":
    main()
