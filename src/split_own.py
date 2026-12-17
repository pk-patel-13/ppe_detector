"""Split the captured sessions into a frozen test set and a train/val set, by session.

Whole sessions go to one side, so near-identical frames never land on both sides.
Run this BEFORE labeling. It copies images (data/raw/own is left untouched) to:

    data/test_own/images/                    frozen test set, never trained or tuned on
    data/labeled/own/images/{train,val}/     frames for training

and writes manifests (SHA-256 + path) to configs/. Once the test manifest exists the test set
is frozen: the script refuses to split again unless --force is given.

Example:
    python src/split_own.py --dry-run
    python src/split_own.py
    python src/split_own.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/capture.yaml"
IMAGE_SUFFIX = ".jpg"
MIN_SESSIONS = 3  # one each for test, val and train


class SplitError(Exception):
    """The sessions cannot be split as asked."""


def choose_sessions(counts: dict[str, int], target: float, max_sessions: int) -> list[str]:
    """Pick the group of sessions whose total frame count is closest to target.

    Args:
        counts: Frames per session.
        target: Wanted number of frames.
        max_sessions: Largest group size allowed (so sessions are left for the other splits).

    Returns:
        Sorted session names. Ties go to the smaller group, then to the alphabetically first one,
        so the result does not depend on dict order.
    """
    names = sorted(counts)
    if max_sessions < 1 or not names:
        raise SplitError("no session available to choose from")
    best: tuple[float, int, tuple[str, ...]] | None = None
    for size in range(1, min(max_sessions, len(names)) + 1):
        for group in combinations(names, size):
            key = (abs(sum(counts[n] for n in group) - target), size, group)
            if best is None or key < best:
                best = key
    assert best is not None
    return list(best[2])


def plan_split(counts: dict[str, int], test_target: int, val_share: float,
               test_sessions: list[str] | None = None) -> dict[str, list[str]]:
    """Assign every session to exactly one of test, val and train.

    Args:
        counts: Frames per session (sessions with zero frames are ignored).
        test_target: Wanted number of test frames.
        val_share: Wanted share of the non-test frames that go to val.
        test_sessions: Fixed test sessions; chosen automatically when None.

    Returns:
        {"test": [...], "val": [...], "train": [...]} with sorted session names.
    """
    counts = {name: n for name, n in counts.items() if n > 0}
    if len(counts) < MIN_SESSIONS:
        raise SplitError(f"need at least {MIN_SESSIONS} non-empty sessions to split by session, found {len(counts)}")
    if test_sessions is None:
        test = choose_sessions(counts, test_target, len(counts) - 2)
    else:
        unknown = sorted(set(test_sessions) - set(counts))
        if unknown:
            raise SplitError(f"unknown or empty test sessions: {unknown}")
        if len(counts) - len(set(test_sessions)) < 2:
            raise SplitError("the test sessions must leave at least 2 sessions for train and val")
        test = sorted(set(test_sessions))
    rest = {name: n for name, n in counts.items() if name not in test}
    val = choose_sessions(rest, val_share * sum(rest.values()), len(rest) - 1)
    train = sorted(set(rest) - set(val))
    return {"test": test, "val": val, "train": train}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_lines(files: list[Path], base: Path) -> list[str]:
    """Return sorted "sha256  relative/posix/path" lines for the given files."""
    return sorted(f"{sha256_file(f)}  {f.relative_to(base).as_posix()}" for f in files)


def verify_manifest(manifest: Path, base: Path, folder: Path) -> list[str]:
    """Compare a manifest with the image files in folder; return a list of problems (empty = ok)."""
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
    actual = {f.relative_to(base).as_posix(): f for f in folder.rglob(f"*{IMAGE_SUFFIX}")}
    problems = [f"missing: {rel}" for rel in sorted(set(expected) - set(actual))]
    problems += [f"not in manifest: {rel}" for rel in sorted(set(actual) - set(expected))]
    problems += [f"changed: {rel}" for rel in sorted(set(expected) & set(actual))
                 if sha256_file(actual[rel]) != expected[rel]]
    return problems


def session_images(raw_dir: Path) -> dict[str, list[Path]]:
    """Return the kept image files of every session folder under raw_dir."""
    if not raw_dir.is_dir():
        raise SplitError(f"no captured sessions: {raw_dir} does not exist")
    return {d.name: sorted(d.glob(f"*{IMAGE_SUFFIX}")) for d in sorted(raw_dir.iterdir()) if d.is_dir()}


def copy_split(images: dict[str, list[Path]], sessions: list[str], image_dir: Path, label_dir: Path) -> list[Path]:
    """Copy the images of the given sessions into image_dir and create the empty label folder."""
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for session in sessions:
        for src in images[session]:
            copied.append(Path(shutil.copy2(src, image_dir / src.name)))
    return copied


def load_config(path: Path) -> dict[str, Any]:
    """Load the capture YAML config."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Split captured sessions by session into a frozen test set and train/val, and write manifests."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"config with the split section (default: {DEFAULT_CONFIG})")
    parser.add_argument("--test-sessions", default=None,
                        help="comma-separated session ids to use as the test set (default: chosen automatically)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, copy nothing")
    parser.add_argument("--verify", action="store_true", help="check the test set against its manifest and exit")
    parser.add_argument("--force", action="store_true",
                        help="split again even though a test manifest exists (this un-freezes the test set)")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    cfg = load_config(Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config)
    split_cfg = cfg["split"]
    test_dir, own_dir = ROOT / split_cfg["test_dir"], ROOT / split_cfg["own_dir"]
    test_manifest = ROOT / split_cfg["test_manifest"]

    if args.verify:
        if not test_manifest.is_file():
            raise SystemExit(f"No manifest yet: {test_manifest}")
        problems = verify_manifest(test_manifest, ROOT, test_dir / "images")
        print("\n".join(problems) if problems else f"OK: {test_dir / 'images'} matches {test_manifest.name}")
        raise SystemExit(1 if problems else 0)

    try:
        images = session_images(ROOT / cfg["capture"]["out_dir"])
        counts = {name: len(files) for name, files in images.items()}
        fixed = [s.strip() for s in args.test_sessions.split(",")] if args.test_sessions else None
        plan = plan_split(counts, int(split_cfg["test_target_frames"]), float(split_cfg["val_share"]), fixed)
    except SplitError as err:
        raise SystemExit(f"ERROR: {err}") from err

    for split, sessions in plan.items():
        print(f"{split:<5} {sum(counts[s] for s in sessions):>4} frames  {', '.join(sessions)}")
    if args.dry_run:
        return
    if test_manifest.exists() and not args.force:
        raise SystemExit(f"The test set is frozen ({test_manifest} exists). Use --force only if you mean to redo it.")
    if args.force:
        for folder in (test_dir / "images", own_dir / "images"):
            shutil.rmtree(folder, ignore_errors=True)

    test_files = copy_split(images, plan["test"], test_dir / "images", test_dir / "labels")
    trainval_files = []
    for split in ("train", "val"):
        trainval_files += copy_split(images, plan[split], own_dir / "images" / split, own_dir / "labels" / split)
    test_manifest.write_text("\n".join(manifest_lines(test_files, ROOT)) + "\n", encoding="utf-8")
    trainval_manifest = ROOT / split_cfg["trainval_manifest"]
    trainval_manifest.write_text("\n".join(manifest_lines(trainval_files, ROOT)) + "\n", encoding="utf-8")
    print(f"Wrote {test_manifest} ({len(test_files)} files) and {trainval_manifest} ({len(trainval_files)} files)")


if __name__ == "__main__":
    main()
