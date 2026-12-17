"""Detect the machine's compute and pick the cheapest setup that still meets the targets.

The rule of thumb is "smallest thing that clears the bar": the n-size model,
the fastest backend available, half precision where it is free (NVIDIA), and
no more frames per second than the 20 FPS target needs. Thresholds live in
``configs/hardware.yaml``.

``train.py`` and ``infer_live.py`` call :func:`detect` and :func:`recommend`
when their device is ``auto``. Run this file directly for a hardware report::

    python src/hardware.py           # human-readable report
    python src/hardware.py --json    # machine-readable
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Hardware:
    """What this machine has."""

    accelerator: str  # "cuda", "mps" or "cpu"
    device: str  # value for Ultralytics `device=`: "0", "mps" or "cpu"
    name: str  # GPU or CPU name
    vram_gb: float  # 0 when no dedicated GPU memory is known
    ram_gb: float
    cpu_cores: int
    os: str
    torch_version: str
    cuda_build: bool  # torch was built with CUDA (False on CPU-only wheels)


@dataclass
class Profile:
    """Recommended settings for this machine."""

    device: str
    train_batch: int
    train_workers: int
    amp: bool
    live_half: bool
    live_fps_cap: int
    live_detect_every: int
    model: str
    notes: list[str] = field(default_factory=list)


def load_config(path: str | Path = REPO_ROOT / "configs/hardware.yaml") -> dict[str, Any]:
    """Read ``configs/hardware.yaml``."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ram_gb() -> float:
    try:
        import psutil  # installed with ultralytics

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:  # pragma: no cover - psutil missing or restricted
        return 0.0


def detect() -> Hardware:
    """Inspect torch and the OS; never raises if no GPU is present."""
    import torch

    cores = os.cpu_count() or 1
    common = dict(
        ram_gb=_ram_gb(),
        cpu_cores=cores,
        os=f"{platform.system()} {platform.machine()}",
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda is not None,
    )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return Hardware("cuda", "0", props.name, round(props.total_memory / 1024**3, 1), **common)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return Hardware("mps", "mps", "Apple GPU (MPS)", 0.0, **common)
    return Hardware("cpu", "cpu", platform.processor() or platform.machine(), 0.0, **common)


def recommend(hw: Hardware, cfg: dict[str, Any]) -> Profile:
    """Turn detected hardware into concrete settings using ``configs/hardware.yaml``.

    Args:
        hw: result of :func:`detect`.
        cfg: parsed ``configs/hardware.yaml``.
    """
    c = cfg[hw.accelerator]
    workers = max(0, min(int(cfg["max_workers"]), hw.cpu_cores - 1))
    batch = int(c["batch"])
    if hw.accelerator == "cuda":
        # Largest batch whose VRAM floor this card meets.
        for min_gb, b in sorted(c["vram_batch"], key=lambda x: x[0]):
            if hw.vram_gb >= min_gb:
                batch = int(b)
    p = Profile(
        device=hw.device,
        train_batch=batch,
        train_workers=workers,
        amp=bool(c["amp"]),
        live_half=bool(c["live_half"]),
        live_fps_cap=int(cfg["live_fps_cap"]),
        live_detect_every=int(c["live_detect_every"]),
        model=str(cfg["model"]),
    )
    if hw.accelerator == "cpu":
        p.notes.append(
            "No GPU found. Full training on CPU can take many hours: run `train.py --smoke` "
            "first and check the per-epoch time before a long run."
        )
        p.notes.append(
            "For live CPU inference, an ONNX or OpenVINO export is usually faster than .pt. "
            "Both need an extra package (onnxruntime / openvino), so it is a Phase 4 decision."
        )
        if hw.os.startswith("Windows") and not hw.cuda_build:
            p.notes.append(
                "torch is a CPU-only build. If this laptop has an NVIDIA GPU, PyPI's Windows "
                "torch wheel can't use it; a CUDA build comes from download.pytorch.org."
            )
    if hw.accelerator == "cuda" and hw.vram_gb and hw.vram_gb < float(cfg["cuda"]["low_vram_gb"]):
        p.notes.append(f"Only {hw.vram_gb} GB VRAM: keep the n model; drop batch if you hit OOM.")
    if hw.accelerator == "mps":
        p.notes.append("Apple MPS: half precision is off because Ultralytics runs MPS in FP32.")
    return p


def apply_auto(device: str | None) -> bool:
    """True if ``device`` means 'pick for me' ("", None or "auto")."""
    return device in (None, "", "auto")


def _main() -> int:
    parser = argparse.ArgumentParser(description="Report this machine's compute and recommended settings.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/hardware.yaml")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args()

    hw = detect()
    prof = recommend(hw, load_config(args.config))
    if args.json:
        print(json.dumps({"hardware": asdict(hw), "profile": asdict(prof)}, indent=2))
        return 0
    print(f"Accelerator : {hw.accelerator}  ({hw.name})")
    if hw.vram_gb:
        print(f"VRAM        : {hw.vram_gb} GB")
    print(f"RAM / cores : {hw.ram_gb} GB / {hw.cpu_cores}")
    print(f"OS / torch  : {hw.os} / torch {hw.torch_version} (CUDA build: {hw.cuda_build})")
    print("\nRecommended")
    print(f"  model={prof.model} device={prof.device} batch={prof.train_batch} "
          f"workers={prof.train_workers} amp={prof.amp}")
    print(f"  live: half={prof.live_half} fps_cap={prof.live_fps_cap} detect_every={prof.live_detect_every}")
    for n in prof.notes:
        print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
