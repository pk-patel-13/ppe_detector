"""Record webcam frames for the own dataset, keeping only frames that pass a clean-data gate.

A few frames per second are checked (not every camera frame). A frame is rejected if it is
blurred, too dark or blown out, or a near-duplicate of the last kept frame. Every checked frame
is logged with its metrics and the decision, so the thresholds can be tuned from real data.

Blur is scene-dependent (a plain wall scores far lower than a busy room), so there is no fixed
blur threshold. Each session starts with a short calibration: the blur score is sampled for a
few seconds and the threshold is set to a share of the median. Stand in the frame and hold
still while it calibrates. The score is taken on the person box when a person is detected
(needs trained weights), otherwise on the whole frame; each has its own threshold.

Output: data/raw/own/<session_id>/ with the kept .jpg files, frames.csv and session.json.

Example:
    python src/capture.py --lighting "daylight, window left" --location "home office" --notes "2 people, one without vest"
    python src/capture.py --lighting "lamp" --location "garage" --blur-thresh 12
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/capture.yaml"

REASON_KEPT = "kept"
REASON_BLUR = "blur"
REASON_DARK = "too_dark"
REASON_BRIGHT = "too_bright"
REASON_CLIPPED = "clipped"
REASON_DUPLICATE = "near_duplicate"

REGION_PERSON = "person"
REGION_FRAME = "frame"

# ITU-R BT.601 luma weights, in OpenCV's blue-green-red channel order.
_BGR_TO_GRAY = np.array([0.114, 0.587, 0.299], dtype=np.float32)

Region = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class GateConfig:
    """Thresholds of the clean-data gate (the `gate` section of configs/capture.yaml)."""

    calibrate_seconds: float
    calibrate_fps: float
    median_ratio: float
    blur_floor: float
    min_region_px: int
    min_mean: float
    max_mean: float
    clip_low: int
    clip_high: int
    max_clipped_share: float
    hash_size: int
    max_hamming_bits: int

    @classmethod
    def from_dict(cls, gate: dict[str, Any]) -> "GateConfig":
        """Build the config from the nested `gate` mapping of the YAML file."""
        return cls(
            calibrate_seconds=float(gate["blur"]["calibrate_seconds"]),
            calibrate_fps=float(gate["blur"]["calibrate_fps"]),
            median_ratio=float(gate["blur"]["median_ratio"]),
            blur_floor=float(gate["blur"]["floor"]),
            min_region_px=int(gate["blur"]["min_region_px"]),
            min_mean=float(gate["exposure"]["min_mean"]),
            max_mean=float(gate["exposure"]["max_mean"]),
            clip_low=int(gate["exposure"]["clip_low"]),
            clip_high=int(gate["exposure"]["clip_high"]),
            max_clipped_share=float(gate["exposure"]["max_clipped_share"]),
            hash_size=int(gate["duplicate"]["hash_size"]),
            max_hamming_bits=int(gate["duplicate"]["max_hamming_bits"]),
        )


@dataclass(frozen=True)
class GateResult:
    """Decision for one frame, with the metrics it was based on."""

    keep: bool
    reason: str
    laplacian_var: float
    blur_region: str       # "person" or "frame": where the blur score was measured
    blur_threshold: float  # the threshold it was compared with
    mean: float
    clipped_share: float
    hamming_bits: int | None  # None when there is no kept frame to compare with
    frame_hash: int


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 frame (H, W, 3) to float32 grayscale (H, W); 2-D input passes through."""
    if frame.ndim == 2:
        return frame.astype(np.float32)
    return frame[..., :3].astype(np.float32) @ _BGR_TO_GRAY


def laplacian_variance(gray: np.ndarray) -> float:
    """Return the variance of the 4-neighbour Laplacian; low values mean a blurred frame."""
    g = gray.astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def blur_score(gray: np.ndarray, region: Region | None, min_region_px: int) -> tuple[float, str]:
    """Return (Laplacian variance, where it was measured).

    The score is taken on the region (a person box) when one is given and it is at least
    min_region_px on both sides after clipping to the frame; otherwise on the whole frame.
    """
    if region is not None:
        height, width = gray.shape
        x1, x2 = (int(min(max(v, 0), width)) for v in (region[0], region[2]))
        y1, y2 = (int(min(max(v, 0), height)) for v in (region[1], region[3]))
        if x2 - x1 >= min_region_px and y2 - y1 >= min_region_px:
            return laplacian_variance(gray[y1:y2, x1:x2]), REGION_PERSON
    return laplacian_variance(gray), REGION_FRAME


def calibrate_threshold(scores: list[float], ratio: float, floor: float) -> float:
    """Return the blur threshold for a session: ratio * median of the sampled scores, at least floor."""
    if not scores:
        return floor
    return max(floor, ratio * statistics.median(scores))


def calibrate_thresholds(scores: dict[str, list[float]], ratio: float, floor: float) -> dict[str, float]:
    """Return one blur threshold per region kind from the calibration samples.

    A kind that was never seen during calibration (for example no person in frame) borrows
    the threshold of the other kind, so it is not left at the bare floor.
    """
    seen = {kind: calibrate_threshold(values, ratio, floor) for kind, values in scores.items() if values}
    fallback = min(seen.values()) if seen else floor
    return {kind: seen.get(kind, fallback) for kind in (REGION_PERSON, REGION_FRAME)}


def exposure_stats(gray: np.ndarray, clip_low: int, clip_high: int) -> tuple[float, float]:
    """Return (mean brightness 0-255, share of pixels clipped to black or white)."""
    clipped = np.count_nonzero(gray <= clip_low) + np.count_nonzero(gray >= clip_high)
    return float(gray.mean()), float(clipped) / gray.size


def dhash(gray: np.ndarray, hash_size: int) -> int:
    """Return a difference hash of hash_size * hash_size bits as an int.

    The frame is averaged down to a (hash_size, hash_size + 1) grid; each bit says whether a
    cell is brighter than its right-hand neighbour.
    """
    rows, cols = hash_size, hash_size + 1
    height, width = gray.shape
    if height < rows or width < cols:
        raise ValueError(f"frame {width}x{height} is too small for hash_size {hash_size}")
    cropped = gray[: height - height % rows, : width - width % cols].astype(np.float32)
    small = cropped.reshape(rows, cropped.shape[0] // rows, cols, cropped.shape[1] // cols).mean(axis=(1, 3))
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    """Return the number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def check_frame(frame: np.ndarray, last_kept_hash: int | None, cfg: GateConfig,
                blur_thresholds: dict[str, float], region: Region | None = None) -> GateResult:
    """Run the clean-data gate on one frame.

    Args:
        frame: BGR uint8 frame (or a 2-D grayscale array).
        last_kept_hash: dhash of the last kept frame, or None if nothing is kept yet.
        cfg: Gate thresholds.
        blur_thresholds: Blur threshold per region kind ("person", "frame"), from calibration
            or from --blur-thresh.
        region: Person box to measure blur on, or None for the whole frame.

    Returns:
        The decision. Checks run in the order blur, exposure, near-duplicate; the first
        failing check gives the reason. Exposure and the duplicate hash always use the whole frame.
    """
    gray = to_gray(frame)
    lap_var, kind = blur_score(gray, region, cfg.min_region_px)
    threshold = blur_thresholds[kind]
    mean, clipped = exposure_stats(gray, cfg.clip_low, cfg.clip_high)
    frame_hash = dhash(gray, cfg.hash_size)
    bits = None if last_kept_hash is None else hamming(frame_hash, last_kept_hash)

    if lap_var < threshold:
        reason = REASON_BLUR
    elif mean < cfg.min_mean:
        reason = REASON_DARK
    elif mean > cfg.max_mean:
        reason = REASON_BRIGHT
    elif clipped > cfg.max_clipped_share:
        reason = REASON_CLIPPED
    elif bits is not None and bits <= cfg.max_hamming_bits:
        reason = REASON_DUPLICATE
    else:
        reason = REASON_KEPT
    return GateResult(reason == REASON_KEPT, reason, lap_var, kind, threshold, mean, clipped, bits, frame_hash)


def load_config(path: Path) -> dict[str, Any]:
    """Load the capture YAML config."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


class PersonFinder:
    """Finds the largest person box in a frame with a trained detector."""

    def __init__(self, weights: Path, conf: float, imgsz: int) -> None:
        # Stop ultralytics from pip-installing packages at runtime; dependencies need approval.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ultralytics import YOLO

        import hardware

        self.model = YOLO(str(weights))
        self.person_ids = [i for i, name in self.model.names.items() if name == REGION_PERSON]
        self.device = hardware.recommend(hardware.detect(), hardware.load_config()).device
        self.conf, self.imgsz = conf, imgsz

    def find(self, frame: np.ndarray) -> Region | None:
        """Return the largest person box (x1, y1, x2, y2), or None if no person is detected."""
        result = self.model.predict(frame, classes=self.person_ids, conf=self.conf, imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes.xyxy.tolist()
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)


def record(cfg: dict[str, Any], session_dir: Path, meta: dict[str, str], max_kept: int | None,
           max_seconds: float | None, show: bool, blur_thresh: float | None = None,
           finder: PersonFinder | None = None) -> dict[str, int]:
    """Record one session from the webcam until 'q' is pressed or max_kept frames are saved.

    Args:
        cfg: Parsed configs/capture.yaml.
        session_dir: Output folder for this session; must not exist yet.
        meta: Free-text session metadata (lighting, location, notes).
        max_kept: Stop after this many kept frames, or None for no limit.
        max_seconds: Stop this many seconds after calibration, or None for no limit.
        show: Show a preview window with the running counts and the blur score.
        blur_thresh: Fixed blur threshold; skips the calibration when given.
        finder: Person detector for measuring blur on the person box, or None for the whole frame.

    Returns:
        Counts per reason (kept and each rejection reason).
    """
    import cv2

    gate = GateConfig.from_dict(cfg["gate"])
    cam_cfg, cap_cfg = cfg["camera"], cfg["capture"]
    interval = 1.0 / float(cap_cfg["save_fps"])

    cap = cv2.VideoCapture(int(cam_cfg["index"]))
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {cam_cfg['index']}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg["height"]))

    thresholds = None if blur_thresh is None else {REGION_PERSON: blur_thresh, REGION_FRAME: blur_thresh}
    calibration: dict[str, list[float]] = {REGION_PERSON: [], REGION_FRAME: []}
    counts: dict[str, int] = {}
    last_hash: int | None = None
    status = ""
    next_check = start_time = time.monotonic()
    calibrate_until = start_time + gate.calibrate_seconds
    session_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now().astimezone()
    frame_size = (0, 0)
    try:
        with (session_dir / "frames.csv").open("w", newline="", encoding="utf-8") as log_file:
            log = csv.writer(log_file)
            log.writerow(["time_s", "file", "reason", "laplacian_var", "blur_region", "blur_threshold", "mean",
                          "clipped_share", "hamming_bits"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera returned no frame; stopping.")
                    break
                height, width = frame.shape[:2]
                frame_size = (width, height)
                if max(width, height) < int(cap_cfg["min_long_side"]):
                    raise SystemExit(f"Camera gives {width}x{height}; need a long side of at least "
                                     f"{cap_cfg['min_long_side']} px.")
                now = time.monotonic()
                if thresholds is None:  # calibrating: sample the blur score, save nothing
                    if now >= next_check:
                        next_check = now + 1.0 / gate.calibrate_fps
                        region = finder.find(frame) if finder else None
                        score, kind = blur_score(to_gray(frame), region, gate.min_region_px)
                        calibration[kind].append(score)
                        status = f"CALIBRATING, hold still: blur {score:.1f} ({kind})"
                    if now >= calibrate_until:
                        thresholds = calibrate_thresholds(calibration, gate.median_ratio, gate.blur_floor)
                        print(f"Blur thresholds after calibration: person {thresholds[REGION_PERSON]:.1f} "
                              f"({len(calibration[REGION_PERSON])} samples), frame {thresholds[REGION_FRAME]:.1f} "
                              f"({len(calibration[REGION_FRAME])} samples)")
                        next_check = start_time = now
                else:
                    if max_seconds is not None and now - start_time >= max_seconds:
                        break
                    if now >= next_check:
                        next_check = now + interval
                        region = finder.find(frame) if finder else None
                        result = check_frame(frame, last_hash, gate, thresholds, region)
                        counts[result.reason] = counts.get(result.reason, 0) + 1
                        name = ""
                        if result.keep:
                            name = f"{session_dir.name}_{counts[REASON_KEPT]:05d}.jpg"
                            cv2.imwrite(str(session_dir / name), frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, int(cap_cfg["jpeg_quality"])])
                            last_hash = result.frame_hash
                        log.writerow([f"{(datetime.now().astimezone() - started).total_seconds():.2f}", name,
                                      result.reason, f"{result.laplacian_var:.1f}", result.blur_region,
                                      f"{result.blur_threshold:.1f}", f"{result.mean:.1f}",
                                      f"{result.clipped_share:.4f}",
                                      "" if result.hamming_bits is None else result.hamming_bits])
                        log_file.flush()  # the log survives a killed process
                        rejected = sum(v for k, v in counts.items() if k != REASON_KEPT)
                        status = (f"kept {counts.get(REASON_KEPT, 0)}  rejected {rejected}  last: {result.reason}  "
                                  f"blur {result.laplacian_var:.1f} / thr {result.blur_threshold:.1f} "
                                  f"({result.blur_region})")
                        if max_kept is not None and counts.get(REASON_KEPT, 0) >= max_kept:
                            break
                if show:
                    preview = frame.copy()  # the saved frame stays clean
                    for colour, thickness in (((0, 0, 0), 4), ((0, 255, 0), 2)):
                        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, thickness)
                        cv2.putText(preview, "q = quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thickness)
                    cv2.imshow("capture", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        session = {
            "session_id": session_dir.name,
            "date": started.isoformat(timespec="seconds"),
            **meta,
            "frame_size": list(frame_size),
            "counts": counts,
            "blur_thresholds": thresholds,
            "blur_threshold_source": "--blur-thresh" if blur_thresh is not None else "calibration",
            "blur_on_person_box": finder is not None,
            "gate": asdict(gate),
            "save_fps": float(cap_cfg["save_fps"]),
        }
        (session_dir / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    return counts


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Record webcam frames for the own dataset; keep only sharp, well-exposed, non-duplicate frames."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"capture config (default: {DEFAULT_CONFIG})")
    parser.add_argument("--session-id", default=None, help="folder name of the session (default: date and time)")
    parser.add_argument("--lighting", required=True, help='lighting of this session, e.g. "daylight" or "lamp at night"')
    parser.add_argument("--location", required=True, help='where it was recorded, e.g. "home office"')
    parser.add_argument("--notes", default="", help="people, clothing, distance, hard cases included")
    parser.add_argument("--max-kept", type=int, default=None, help="stop after this many kept frames")
    parser.add_argument("--max-seconds", type=float, default=None, help="stop this many seconds after calibration")
    parser.add_argument("--blur-thresh", type=float, default=None,
                        help="fixed blur threshold (variance of the Laplacian); skips the calibration")
    parser.add_argument("--weights", default=None,
                        help="detector for measuring blur on the person box (default: gate.blur.person_weights "
                             "from the config, if that file exists)")
    parser.add_argument("--no-person", action="store_true", help="always measure blur on the whole frame")
    parser.add_argument("--no-show", action="store_true",
                        help="no preview window (stop with --max-kept, --max-seconds or Ctrl+C)")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    config_path = Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config
    cfg = load_config(config_path)
    session_id = args.session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = ROOT / cfg["capture"]["out_dir"] / session_id
    if session_dir.exists():
        raise SystemExit(f"Session folder already exists: {session_dir}")

    finder = None
    if not args.no_person:
        blur_cfg = cfg["gate"]["blur"]
        weights = Path(args.weights or blur_cfg["person_weights"])
        weights = weights if weights.is_absolute() else ROOT / weights
        if weights.is_file():
            finder = PersonFinder(weights, float(blur_cfg["person_conf"]), int(blur_cfg["person_imgsz"]))
            print(f"Blur is measured on the person box when a person is detected ({weights.name}).")
        elif args.weights:
            raise SystemExit(f"File not found: {weights}")
        else:
            print(f"No detector at {weights}; blur is measured on the whole frame.")

    meta = {"lighting": args.lighting, "location": args.location, "notes": args.notes}
    try:
        counts = record(cfg, session_dir, meta, args.max_kept, args.max_seconds, show=not args.no_show,
                        blur_thresh=args.blur_thresh, finder=finder)
    except KeyboardInterrupt:
        counts = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))["counts"]
    print(f"Session {session_id}: {session_dir}")
    for reason, count in sorted(counts.items()):
        print(f"  {reason:<15} {count}")
    if counts and not counts.get(REASON_KEPT) and REASON_DARK in counts and set(counts) <= {REASON_DARK, REASON_BLUR}:
        print("Nothing kept and the frames were dark. If the room is lit, the camera may be switched "
              "off: check the laptop's camera privacy key or shutter (it then sends a black placeholder image).")


if __name__ == "__main__":
    main()
