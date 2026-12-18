"""Measure the per-person compliance accuracy of rules.py on the frozen own test set.

The YOLO labels say where a helmet is, not whether it is worn (a helmet in a hand is still a
helmet box). The truth for "worn or not" is a small hand-filled CSV, one row per labeled person:

    frame, person_id, x1, y1, x2, y2, helmet_worn, vest_worn

Steps (test frames only; the CSV stays under data/, which is gitignored):

    python src/rules_check.py --init        # write the CSV from the person boxes, answers empty
    python src/rules_check.py --annotate    # window: h = helmet worn, v = vest worn, n = next
    python src/rules_check.py               # rules on the hand-labeled boxes (tests the geometry)
    python src/rules_check.py --weights runs/detect/phase1_baseline_n/weights/best.pt
                                            # rules on model predictions (end to end)

Tune configs/rules.yaml on train/val frames only, never from these numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rules import HELMET, PERSON, VEST, Box, RulesConfig, evaluate_frame, load_config  # noqa: E402

NAMES = {0: PERSON, 1: HELMET, 2: VEST}
FIELDS = ["frame", "person_id", "x1", "y1", "x2", "y2", "helmet_worn", "vest_worn"]
DEFAULT_TEST_DIR = "data/test_own"
CSV_NAME = "compliance.csv"
MATCH_IOU = 0.5  # a predicted person counts as the labeled person at or above this overlap
YES, NO = "1", "0"


def read_boxes(label_file: Path, width: int, height: int) -> list[Box]:
    """Read a YOLO label file as pixel boxes with confidence 1; a missing file means no boxes."""
    boxes: list[Box] = []
    if not label_file.is_file():
        return boxes
    for line in label_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cls, cx, cy, w, h = (float(v) for v in line.split()[:5])
            boxes.append(Box((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width,
                             (cy + h / 2) * height, NAMES[int(cls)]))
    return boxes


def iou(a: Box, b: Box) -> float:
    """Return the intersection over union of two boxes."""
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / (a.width * a.height + b.width * b.height - inter)


def row_box(row: dict[str, str]) -> Box:
    """Return the person box stored in a CSV row."""
    return Box(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]), PERSON)


def check_frame(rows: list[dict[str, str]], detections: list[Box], cfg: RulesConfig) -> list[dict[str, Any]]:
    """Compare the rules' verdict with the hand-filled truth for the people of one frame.

    Args:
        rows: CSV rows of this frame (answered ones only).
        detections: boxes the rules run on: the hand labels, or model predictions.
        cfg: rule thresholds.

    Returns:
        One dict per row with ``found`` (a person box matched the labeled person), and
        ``helmet_ok`` / ``vest_ok`` (rules agree with the truth; False when not found).
    """
    statuses = evaluate_frame(detections, cfg)
    out = []
    for row in rows:
        truth = row_box(row)
        best = max(statuses, key=lambda s: iou(s.person, truth), default=None)
        found = best is not None and iou(best.person, truth) >= MATCH_IOU
        out.append({
            "frame": row["frame"], "person_id": row["person_id"], "found": found,
            "helmet_ok": found and best.has_helmet == (row["helmet_worn"] == YES),
            "vest_ok": found and best.has_vest == (row["vest_worn"] == YES),
        })
    return out


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Turn per-person results into counts and accuracies (share of all labeled people)."""
    n = len(results)
    counts = {
        "people": n,
        "person_found": sum(r["found"] for r in results),
        "helmet_correct": sum(r["helmet_ok"] for r in results),
        "vest_correct": sum(r["vest_ok"] for r in results),
        "both_correct": sum(r["helmet_ok"] and r["vest_ok"] for r in results),
    }
    for key in ("person_found", "helmet_correct", "vest_correct", "both_correct"):
        counts[f"{key}_share"] = round(counts[key] / n, 4) if n else 0.0
    return counts


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read the compliance CSV."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    """Write the compliance CSV."""
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def init_csv(test_dir: Path, csv_path: Path) -> int:
    """Create the CSV with one unanswered row per labeled person box; return the row count."""
    import cv2

    rows = []
    for image in sorted((test_dir / "images").glob("*.jpg")):
        height, width = cv2.imread(str(image)).shape[:2]
        people = [b for b in read_boxes(test_dir / "labels" / f"{image.stem}.txt", width, height) if b.label == PERSON]
        for i, box in enumerate(people):
            rows.append({"frame": image.name, "person_id": str(i), "x1": f"{box.x1:.0f}", "y1": f"{box.y1:.0f}",
                         "x2": f"{box.x2:.0f}", "y2": f"{box.y2:.0f}", "helmet_worn": "", "vest_worn": ""})
    save_rows(csv_path, rows)
    return len(rows)


def annotate(test_dir: Path, csv_path: Path) -> None:
    """Step through the people in a window and record helmet worn / vest worn for each."""
    import cv2

    rows = load_rows(csv_path)
    index = next((i for i, r in enumerate(rows) if r["helmet_worn"] == ""), 0)
    window = "rules_check"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    while 0 <= index < len(rows):
        row = rows[index]
        for key in ("helmet_worn", "vest_worn"):  # an unseen person starts as "not worn"
            row[key] = row[key] or NO
        frame = cv2.imread(str(test_dir / "images" / row["frame"]))
        key = 0
        while key not in (ord("n"), ord(" "), ord("p"), ord("q")):
            view = frame.copy()
            box = row_box(row)
            cv2.rectangle(view, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (0, 255, 255), 2)
            text = (f"{index + 1}/{len(rows)}  [h] helmet worn: {'YES' if row['helmet_worn'] == YES else 'no'}   "
                    f"[v] vest worn: {'YES' if row['vest_worn'] == YES else 'no'}   n next, p previous, q quit")
            cv2.putText(view, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(view, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("h"):
                row["helmet_worn"] = NO if row["helmet_worn"] == YES else YES
            elif key == ord("v"):
                row["vest_worn"] = NO if row["vest_worn"] == YES else YES
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
        save_rows(csv_path, rows)
        if key == ord("q"):
            break
        index += -1 if key == ord("p") else 1
    cv2.destroyAllWindows()


def predictions(weights: Path, images: list[Path], imgsz: int) -> dict[str, list[Box]]:
    """Run the model on the images and return its boxes per file name."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    import hardware

    device = hardware.recommend(hardware.detect(), hardware.load_config()).device
    model = YOLO(str(weights))
    out = {}
    for image in images:
        result = model.predict(str(image), imgsz=imgsz, device=device, conf=0.05, verbose=False)[0]
        out[image.name] = [Box(*xyxy, model.names[int(cls)], float(conf)) for xyxy, cls, conf in
                           zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]
    return out


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Per-person compliance accuracy of rules.py on the frozen own test set, "
                    "against a hand-filled CSV (helmet worn, vest worn)."
    )
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR, help=f"test set folder (default: {DEFAULT_TEST_DIR})")
    parser.add_argument("--rules", type=Path, default=REPO_ROOT / "configs/rules.yaml")
    parser.add_argument("--init", action="store_true", help="create the CSV from the labeled person boxes")
    parser.add_argument("--annotate", action="store_true", help="fill the CSV in a window (h, v, n, p, q)")
    parser.add_argument("--weights", help="run the rules on this model's predictions instead of the hand labels")
    parser.add_argument("--out", help="optional path to write the result as JSON")
    args = parser.parse_args()

    test_dir = Path(args.test_dir) if Path(args.test_dir).is_absolute() else REPO_ROOT / args.test_dir
    csv_path = test_dir / CSV_NAME
    if args.init:
        if csv_path.exists():
            raise SystemExit(f"{csv_path} already exists; delete it yourself if you mean to start over.")
        print(f"Wrote {init_csv(test_dir, csv_path)} rows to {csv_path}. Fill it with --annotate.")
        return 0
    if not csv_path.is_file():
        raise SystemExit(f"{csv_path} not found; run with --init first.")
    if args.annotate:
        annotate(test_dir, csv_path)
        return 0

    import cv2
    import yaml

    rows = load_rows(csv_path)
    answered = [r for r in rows if r["helmet_worn"] in (YES, NO) and r["vest_worn"] in (YES, NO)]
    if len(answered) < len(rows):
        print(f"WARNING: {len(rows) - len(answered)} of {len(rows)} rows are unanswered and are skipped.")
    cfg = load_config(args.rules)
    frames = sorted({r["frame"] for r in answered})
    if args.weights:
        weights = Path(args.weights) if Path(args.weights).is_absolute() else REPO_ROOT / args.weights
        imgsz = int(yaml.safe_load((REPO_ROOT / "configs/train.yaml").read_text(encoding="utf-8"))["train"]["imgsz"])
        boxes = predictions(weights, [test_dir / "images" / f for f in frames], imgsz)
    else:
        boxes = {}
        for frame in frames:
            height, width = cv2.imread(str(test_dir / "images" / frame)).shape[:2]
            boxes[frame] = read_boxes(test_dir / "labels" / f"{Path(frame).stem}.txt", width, height)

    results = []
    for frame in frames:
        results += check_frame([r for r in answered if r["frame"] == frame], boxes[frame], cfg)
    summary = {"boxes_from": args.weights or "hand labels", **summarize(results),
               "wrong": [r for r in results if not (r["helmet_ok"] and r["vest_ok"])]}
    print(json.dumps({k: v for k, v in summary.items() if k != "wrong"}, indent=2))
    print(f"{len(summary['wrong'])} people wrong" + (f"; details in {args.out}" if args.out else "; use --out for the list"))
    if args.out:
        out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
