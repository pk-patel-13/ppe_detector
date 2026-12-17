"""Draw and correct YOLO boxes on the own frames with a small OpenCV window (no extra dependency).

Reads and writes the YOLO txt files directly (labels folder next to the images folder).
Frames you have stepped past are recorded in <labels>/.reviewed, so a later run resumes at the
first unreviewed frame. Rules for what to label are in docs/LABELING.md.

Mouse:  drag on empty space = new box (current class) | click a box = select it
        drag a corner of the selected box = resize it
Keys:   1 person, 2 helmet, 3 vest (sets the current class; also re-classes the selected box)
        x = delete selected box | c = clear all boxes on this frame
        n or space = save and next | p = save and previous | q = save and quit

Example:
    python src/label_tool.py --images data/test_own/images
    python src/label_tool.py --images data/labeled/own/images/train
    python src/label_tool.py --images data/labeled/own/images/train --qa 0.1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("person", "helmet", "vest")
CLASS_COLORS = ((255, 160, 0), (0, 220, 255), (0, 255, 0))  # BGR, one per class
IMAGE_SUFFIX = ".jpg"
REVIEWED_FILE = ".reviewed"
MIN_BOX_PX = 4       # drags smaller than this are treated as clicks, not new boxes
CORNER_GRAB_PX = 12  # how close a click must be to a corner to grab it
QA_SEED = 0

Box = tuple[int, float, float, float, float]  # class id, x1, y1, x2, y2 in pixels


def label_path(image: Path) -> Path:
    """Return the label file for an image: the last 'images' folder in the path becomes 'labels'."""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def parse_labels(text: str, width: int, height: int) -> list[Box]:
    """Convert YOLO rows ("class cx cy w h", normalised) to pixel boxes."""
    boxes: list[Box] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()[:5]
        cx_, cy_, w_, h_ = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        boxes.append((int(cls), cx_ - w_ / 2, cy_ - h_ / 2, cx_ + w_ / 2, cy_ + h_ / 2))
    return boxes


def format_labels(boxes: list[Box], width: int, height: int) -> str:
    """Convert pixel boxes to YOLO rows, clipped to the image; empty string for no boxes."""
    rows = []
    for cls, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
        y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
        rows.append(f"{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                    f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return "\n".join(rows) + ("\n" if rows else "")


def box_at(boxes: list[Box], x: float, y: float) -> int | None:
    """Return the index of the smallest box containing the point, or None."""
    hits = [(abs((b[3] - b[1]) * (b[4] - b[2])), i) for i, b in enumerate(boxes)
            if min(b[1], b[3]) <= x <= max(b[1], b[3]) and min(b[2], b[4]) <= y <= max(b[2], b[4])]
    return min(hits)[1] if hits else None


def corner_at(box: Box, x: float, y: float, grab: float) -> tuple[int, int] | None:
    """Return which corner of the box is within grab pixels of the point, as (x index, y index).

    The indices point into the box tuple (1 or 3 for x, 2 or 4 for y); None if no corner is close.
    """
    for xi in (1, 3):
        for yi in (2, 4):
            if abs(box[xi] - x) <= grab and abs(box[yi] - y) <= grab:
                return xi, yi
    return None


def count_changes(before: str, after: str) -> dict[str, int]:
    """Compare two label files row by row; a moved or re-classed box counts as changed once."""
    old, new = set(before.splitlines()) - {""}, set(after.splitlines()) - {""}
    removed, added = len(old - new), len(new - old)
    changed = min(removed, added)
    return {"boxes_before": len(old), "changed": changed, "added": added - changed, "deleted": removed - changed}


def qa_sample(images: list[Path], share: float, seed: int) -> list[Path]:
    """Return a fixed random sample of the images (at least one), in sorted order."""
    k = max(1, round(len(images) * share))
    return sorted(random.Random(seed).sample(images, min(k, len(images))))


class Editor:
    """State of the box editor for one frame, driven by mouse events."""

    def __init__(self) -> None:
        self.boxes: list[Box] = []
        self.current_class = 0
        self.selected: int | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_now: tuple[int, int] | None = None
        self.corner: tuple[int, int] | None = None

    def load(self, boxes: list[Box]) -> None:
        """Start editing a new frame."""
        self.boxes, self.selected, self.drag_start, self.drag_now, self.corner = boxes, None, None, None, None

    def press(self, x: int, y: int) -> None:
        """Mouse button down: grab a corner of the selected box, or start a click/drag."""
        if self.selected is not None:
            self.corner = corner_at(self.boxes[self.selected], x, y, CORNER_GRAB_PX)
        self.drag_start = self.drag_now = (x, y)

    def move(self, x: int, y: int) -> None:
        """Mouse moved with the button down."""
        if self.drag_start is None:
            return
        self.drag_now = (x, y)
        if self.corner is not None and self.selected is not None:
            box = list(self.boxes[self.selected])
            box[self.corner[0]], box[self.corner[1]] = x, y
            self.boxes[self.selected] = tuple(box)  # type: ignore[assignment]

    def release(self, x: int, y: int) -> None:
        """Mouse button up: finish a resize, add a new box, or select the box under the click."""
        if self.drag_start is None:
            return
        x0, y0 = self.drag_start
        if self.corner is None:
            if abs(x - x0) >= MIN_BOX_PX and abs(y - y0) >= MIN_BOX_PX:
                self.boxes.append((self.current_class, min(x0, x), min(y0, y), max(x0, x), max(y0, y)))
                self.selected = len(self.boxes) - 1
            else:
                self.selected = box_at(self.boxes, x, y)
        self.drag_start = self.drag_now = self.corner = None

    def set_class(self, cls: int) -> None:
        """Set the current class and re-class the selected box."""
        self.current_class = cls
        if self.selected is not None:
            self.boxes[self.selected] = (cls, *self.boxes[self.selected][1:])

    def delete_selected(self) -> None:
        """Delete the selected box."""
        if self.selected is not None:
            del self.boxes[self.selected]
            self.selected = None


def run(images: list[Path], image_dir: Path, start: int) -> dict[str, int]:
    """Open the editor window and step through the images; return the summed change counts."""
    import cv2

    reviewed_path = label_path(image_dir / "x.jpg").parent / REVIEWED_FILE
    reviewed = set(reviewed_path.read_text(encoding="utf-8").split()) if reviewed_path.exists() else set()
    editor = Editor()
    totals = {"frames": 0, "boxes_before": 0, "changed": 0, "added": 0, "deleted": 0}
    window = "label_tool"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            editor.press(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            editor.move(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            editor.release(x, y)

    cv2.setMouseCallback(window, on_mouse)
    index = start
    while 0 <= index < len(images):
        image_file = images[index]
        frame = cv2.imread(str(image_file))
        if frame is None:
            raise SystemExit(f"Could not read {image_file}")
        height, width = frame.shape[:2]
        labels = label_path(image_file)
        before = labels.read_text(encoding="utf-8") if labels.exists() else ""
        editor.load(parse_labels(before, width, height))
        key = 0
        while key not in (ord("n"), ord(" "), ord("p"), ord("q")):
            view = frame.copy()
            for i, (cls, x1, y1, x2, y2) in enumerate(editor.boxes):
                thick = 3 if i == editor.selected else 1
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), CLASS_COLORS[cls], thick)
                cv2.putText(view, CLASS_NAMES[cls], (int(min(x1, x2)), int(min(y1, y2)) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLORS[cls], 1)
            if editor.drag_start and editor.drag_now and editor.corner is None:
                cv2.rectangle(view, editor.drag_start, editor.drag_now, CLASS_COLORS[editor.current_class], 1)
            status = (f"{index + 1}/{len(images)} {image_file.name}  class: {CLASS_NAMES[editor.current_class]}  "
                      f"boxes: {len(editor.boxes)}{'  (reviewed)' if image_file.name in reviewed else ''}")
            cv2.putText(view, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(view, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("1"), ord("2"), ord("3")):
                editor.set_class(key - ord("1"))
            elif key == ord("x"):
                editor.delete_selected()
            elif key == ord("c"):
                editor.load([])
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")  # window closed
        after = format_labels(editor.boxes, width, height)
        labels.parent.mkdir(parents=True, exist_ok=True)
        # Unchanged files are not rewritten, so re-formatting never shows up as a change.
        if parse_labels(before, width, height) != editor.boxes or not labels.exists():
            labels.write_text(after, encoding="utf-8")
            change = count_changes(before, after)
        else:
            change = count_changes(before, before)
        for name, value in change.items():
            totals[name] += value
        totals["frames"] += 1
        reviewed.add(image_file.name)
        reviewed_path.write_text("\n".join(sorted(reviewed)) + "\n", encoding="utf-8")
        if key == ord("q"):
            break
        index += -1 if key == ord("p") else 1
    cv2.destroyAllWindows()
    return totals


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Draw and correct YOLO boxes (person, helmet, vest) in an OpenCV window.",
        epilog="Mouse: drag = new box, click = select, drag a corner of the selected box = resize. "
               "Keys: 1/2/3 class, x delete, c clear, n/space next, p previous, q quit. All of them save.",
    )
    parser.add_argument("--images", required=True, help="image folder with 'images' in its path, e.g. data/test_own/images")
    parser.add_argument("--all", action="store_true", help="start at the first frame instead of the first unreviewed one")
    parser.add_argument("--qa", type=float, default=None, metavar="SHARE",
                        help="re-check a fixed random share of the frames (e.g. 0.1) and report the boxes changed")
    parser.add_argument("--qa-out", default=None, help="with --qa: write the change counts to this JSON file")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    image_dir = Path(args.images) if Path(args.images).is_absolute() else ROOT / args.images
    if not image_dir.is_dir() or "images" not in image_dir.parts:
        raise SystemExit(f"Not an image folder with 'images' in its path: {image_dir}")
    images = sorted(image_dir.glob(f"*{IMAGE_SUFFIX}"))
    if not images:
        raise SystemExit(f"No {IMAGE_SUFFIX} files in {image_dir}")

    start = 0
    if args.qa is not None:
        images = qa_sample(images, args.qa, QA_SEED)
    elif not args.all:
        reviewed_path = label_path(image_dir / "x.jpg").parent / REVIEWED_FILE
        reviewed = set(reviewed_path.read_text(encoding="utf-8").split()) if reviewed_path.exists() else set()
        start = next((i for i, img in enumerate(images) if img.name not in reviewed), len(images))
        if start == len(images):
            raise SystemExit("Every frame here is reviewed. Use --all to go through them again.")

    totals = run(images, image_dir, start)
    print(json.dumps(totals))
    if args.qa is not None and args.qa_out:
        out = Path(args.qa_out) if Path(args.qa_out).is_absolute() else ROOT / args.qa_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"images": str(image_dir), "share": args.qa, **totals}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
