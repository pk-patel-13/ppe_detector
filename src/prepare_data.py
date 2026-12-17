"""Download Ultralytics Construction-PPE and convert it to our 3-class dataset.

The source dataset has 12 classes (helmet, gloves, vest, ..., Person, no_helmet,
...). Our design detects only what is present, so this script keeps the boxes
named in ``configs/prepare_data.yaml`` (``Person``, ``helmet``, ``vest``) and
renumbers them to match ``configs/data.yaml`` (0 person, 1 helmet, 2 vest).
Every other box, including the ``no_*`` classes, is dropped. Images with no
kept boxes stay in as background (negative) images.

Steps:
1. download the zip from Ultralytics' GitHub release into ``data/raw/`` (skipped
   if already there);
2. extract it, refusing any archive member that would escape the target folder;
3. verify every image against the SHA-256 in the dataset's ``manifest.jsonl``;
4. write ``data/ppe3/{images,labels}/{train,val}`` and print per-class counts.

Usage: ``python src/prepare_data.py --help``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict:
    """Read a YAML file into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` unless it already exists (writes via a .part file)."""
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return
    if not url.startswith("https://github.com/ultralytics/"):
        raise ValueError(f"refusing to download from an unvetted source: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:  # noqa: S310 (https only)
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)


def safe_extract(zip_path: Path, target: Path) -> None:
    """Extract ``zip_path`` into ``target``, rejecting absolute or ``..`` member paths."""
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            dest = (target / member).resolve()
            if target != dest and target not in dest.parents:
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(target)


def sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(src: Path) -> int:
    """Check every image listed in ``manifest.jsonl``; return the number verified."""
    manifest = src / "manifest.jsonl"
    if not manifest.exists():
        print("[warn] no manifest.jsonl, skipping hash check")
        return 0
    n = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        img = src / "images" / rec["split"] / rec["file"]
        if sha256(img) != rec["sha256"]:
            raise ValueError(f"hash mismatch: {img}")
        n += 1
    return n


def build_id_map(src_names: dict[int, str], keep: dict[str, str], dst_names: list[str]) -> dict[int, int]:
    """Map source class ids to target ids.

    Args:
        src_names: source ``names`` from its data.yaml, e.g. ``{5: "Person"}``.
        keep: source name -> target name, e.g. ``{"Person": "person"}``.
        dst_names: target class names in id order.
    """
    by_name = {name: int(i) for i, name in src_names.items()}
    missing = [n for n in keep if n not in by_name]
    if missing:
        raise ValueError(f"source dataset has no class named {missing}")
    return {by_name[s]: dst_names.index(d) for s, d in keep.items()}


def remap_label_file(src: Path, dst: Path, id_map: dict[int, int]) -> Counter:
    """Rewrite one YOLO label file keeping only mapped classes; return kept counts per target id."""
    counts: Counter = Counter()
    lines = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        if cls in id_map:
            new = id_map[cls]
            lines.append(" ".join([str(new), *parts[1:]]))
            counts[new] += 1
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return counts


def convert(src: Path, out: Path, id_map: dict[int, int], splits: list[str]) -> dict[str, Counter]:
    """Copy images and write remapped labels for each split; return counts per split."""
    stats: dict[str, Counter] = {}
    for split in splits:
        img_dir, lbl_dir = src / "images" / split, src / "labels" / split
        out_img, out_lbl = out / "images" / split, out / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        c: Counter = Counter()
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            shutil.copy2(img, out_img / img.name)
            lbl = lbl_dir / f"{img.stem}.txt"
            kept = remap_label_file(lbl, out_lbl / lbl.name, id_map) if lbl.exists() else Counter()
            if not lbl.exists():
                (out_lbl / lbl.name).write_text("", encoding="utf-8")
            c.update(kept)
            c["images"] += 1
            c["background_images"] += int(not kept)
        stats[split] = c
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/prepare_data.yaml")
    parser.add_argument("--src", type=Path, help="already-extracted dataset folder (skips download)")
    parser.add_argument("--skip-verify", action="store_true", help="skip SHA-256 check of images")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = load_yaml(REPO_ROOT / cfg["data_yaml"])
    dst_names = [data_cfg["names"][i] for i in sorted(data_cfg["names"])]
    raw_dir = REPO_ROOT / cfg["raw_dir"]
    out_dir = REPO_ROOT / cfg["out_dir"]

    if args.src:
        src = args.src
    else:
        zip_path = raw_dir / Path(cfg["url"]).name
        download(cfg["url"], zip_path)
        src = raw_dir / cfg["extract_folder"]
        if not src.exists():
            safe_extract(zip_path, raw_dir)

    if not args.skip_verify:
        print(f"[verify] {verify_manifest(src)} images match manifest SHA-256")

    id_map = build_id_map(load_yaml(src / "data.yaml")["names"], cfg["keep"], dst_names)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    stats = convert(src, out_dir, id_map, cfg["splits"])

    for split, c in stats.items():
        per_cls = ", ".join(f"{dst_names[i]}={c[i]}" for i in range(len(dst_names)))
        print(f"[{split}] images={c['images']} background={c['background_images']} {per_cls}")
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
