"""Live webcam (or video / image folder) demo: detect person/helmet/vest and show compliance.

Phase 1 version: per-frame rules only (no tracking, no N-frame smoothing, no
alerts; those arrive in Phase 3). Hardware is picked automatically (see
``src/hardware.py``) and two power savers are on by default:

* ``--fps-cap``: never process more frames per second than the target needs;
* ``--detect-every``: run the detector on every k-th frame and reuse its boxes
  in between (k=2 on CPU by default).

Shows FPS so the >= 20 FPS target can be checked. Press ``q`` to quit.

Examples::

    python src/infer_live.py --weights runs/detect/phase1_baseline_n/weights/best.pt
    python src/infer_live.py --weights best.pt --source clip.mp4 --fps-cap 0   # uncapped benchmark
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hardware  # noqa: E402
from rules import Box, evaluate_frame, load_config  # noqa: E402

GREEN, RED, GREY = (0, 200, 0), (0, 0, 230), (160, 160, 160)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def frames(source: str) -> Iterator[Any]:
    """Yield BGR frames from a webcam index, a video file or a folder of images."""
    import cv2

    path = Path(source)
    if path.is_dir():
        for img in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            frame = cv2.imread(str(img))
            if frame is not None:
                yield frame
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source {source!r}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def to_boxes(result: Any, names: dict[int, str]) -> list[Box]:
    """Convert one Ultralytics result into rule boxes."""
    b = result.boxes
    return [
        Box(*map(float, xyxy), label=names[int(c)], conf=float(p))
        for xyxy, c, p in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Live PPE detection demo (Phase 1, per-frame rules).")
    parser.add_argument("--weights", required=True, help="trained .pt (or exported) model")
    parser.add_argument("--source", default="0", help="webcam index, video path or image folder (default 0)")
    parser.add_argument("--rules", type=Path, default=REPO_ROOT / "configs/rules.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'mps', '0'")
    parser.add_argument("--fps-cap", type=int, help="max frames/s to process, 0 = uncapped (default from hardware.yaml)")
    parser.add_argument("--detect-every", type=int, help="run detector every k frames (default from hardware profile)")
    parser.add_argument("--no-show", action="store_true", help="no window (headless FPS check)")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    args = parser.parse_args()

    import cv2
    from ultralytics import YOLO

    hw = hardware.detect()
    prof = hardware.recommend(hw, hardware.load_config())
    device = prof.device if hardware.apply_auto(args.device) else args.device
    half = prof.live_half and device not in ("cpu", "mps")
    fps_cap = prof.live_fps_cap if args.fps_cap is None else args.fps_cap
    every = max(1, prof.live_detect_every if args.detect_every is None else args.detect_every)
    print(f"[hardware] {hw.accelerator} ({hw.name}) device={device} half={half} "
          f"fps_cap={fps_cap or 'off'} detect_every={every}")

    cfg = load_config(args.rules)
    model = YOLO(args.weights)
    names = model.names
    min_conf = min(cfg.min_conf.values())
    min_dt = 1.0 / fps_cap if fps_cap else 0.0

    fps, last, n, n_det = 0.0, time.perf_counter(), 0, 0
    boxes: list[Box] = []
    for frame in frames(args.source):
        if n % every == 0:
            result = model.predict(frame, imgsz=args.imgsz, conf=min_conf, device=device,
                                   quantize=16 if half else None, verbose=False)[0]
            boxes = to_boxes(result, names)
            n_det += 1
        for b in boxes:
            if b.label != "person":
                cv2.rectangle(frame, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), GREY, 1)
        for s in evaluate_frame(boxes, cfg):
            p = s.person
            color = GREEN if s.compliant else RED
            text = "OK" if s.compliant else "NO " + "+".join(s.missing)
            cv2.rectangle(frame, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), color, 2)
            cv2.putText(frame, text, (int(p.x1), max(15, int(p.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Sleep off the rest of the frame budget instead of spinning the CPU/GPU.
        spare = min_dt - (time.perf_counter() - last)
        if spare > 0:
            time.sleep(spare)
        now = time.perf_counter()
        inst = 1.0 / max(now - last, 1e-6)
        fps = 0.9 * fps + 0.1 * inst if fps else inst
        last = now
        cv2.putText(frame, f"{fps:.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        n += 1
        if args.max_frames and n >= args.max_frames:
            break
        if args.no_show:
            continue
        cv2.imshow("PPE detector (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if not args.no_show:
        cv2.destroyAllWindows()
    print(f"[done] {n} frames, {n_det} detector runs, smoothed FPS {fps:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
