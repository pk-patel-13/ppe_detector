"""Live webcam (or video file) demo: detect person/helmet/vest and show per-person compliance.

Phase 1 version: per-frame rules only (no tracking, no N-frame smoothing, no
alerts; those arrive in Phase 3). Shows FPS so the >= 20 FPS target can be
checked on the laptop. Press ``q`` to quit.

Examples::

    python src/infer_live.py --weights runs/detect/phase1_baseline_n/weights/best.pt
    python src/infer_live.py --weights best.pt --source clip.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rules import Box, evaluate_frame, load_config  # noqa: E402

GREEN, RED, GREY = (0, 200, 0), (0, 0, 230), (160, 160, 160)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live PPE detection demo (Phase 1, per-frame rules).")
    parser.add_argument("--weights", required=True, help="trained .pt (or exported) model")
    parser.add_argument("--source", default="0", help="webcam index or video path (default 0)")
    parser.add_argument("--rules", type=Path, default=REPO_ROOT / "configs/rules.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="'' auto, 'cpu', '0'")
    parser.add_argument("--no-show", action="store_true", help="no window (headless FPS check)")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    args = parser.parse_args()

    import cv2
    from ultralytics import YOLO

    cfg = load_config(args.rules)
    model = YOLO(args.weights)
    names = model.names
    min_conf = min(cfg.min_conf.values())
    source = int(args.source) if args.source.isdigit() else args.source

    fps, last, n = 0.0, time.perf_counter(), 0
    for result in model.predict(source, stream=True, imgsz=args.imgsz, conf=min_conf, device=args.device, verbose=False):
        frame = result.orig_img
        boxes = [
            Box(*map(float, xyxy), label=names[int(c)], conf=float(p))
            for xyxy, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())
        ]
        for b in boxes:
            if b.label != "person":
                cv2.rectangle(frame, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), GREY, 1)
        for s in evaluate_frame(boxes, cfg):
            p = s.person
            color = GREEN if s.compliant else RED
            text = "OK" if s.compliant else "NO " + "+".join(s.missing)
            cv2.rectangle(frame, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), color, 2)
            cv2.putText(frame, text, (int(p.x1), max(15, int(p.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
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
    print(f"[done] {n} frames, smoothed FPS {fps:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
