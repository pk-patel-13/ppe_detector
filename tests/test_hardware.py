"""Unit tests for the hardware profile logic in src/hardware.py (no GPU needed)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hardware import Hardware, apply_auto, load_config, recommend  # noqa: E402

CFG = load_config(ROOT / "configs/hardware.yaml")


def hw(accel: str, vram: float = 0.0, cores: int = 8, os_name: str = "Linux x86_64", cuda_build: bool = True) -> Hardware:
    device = {"cuda": "0", "mps": "mps", "cpu": "cpu"}[accel]
    return Hardware(accel, device, "test", vram, 16.0, cores, os_name, "x", cuda_build)


def test_cuda_6gb_gets_batch_16_and_half() -> None:
    p = recommend(hw("cuda", vram=6.0), CFG)
    assert (p.device, p.train_batch, p.amp, p.live_half, p.live_detect_every) == ("0", 16, True, True, 1)


def test_cuda_small_vram_gets_small_batch_and_note() -> None:
    p = recommend(hw("cuda", vram=3.8), CFG)
    assert p.train_batch == 4
    assert any("VRAM" in n for n in p.notes)


def test_cpu_skips_frames_and_warns() -> None:
    p = recommend(hw("cpu"), CFG)
    assert p.device == "cpu" and not p.amp and not p.live_half
    assert p.live_detect_every == 2
    assert any("No GPU" in n for n in p.notes)


def test_windows_cpu_only_torch_note() -> None:
    p = recommend(hw("cpu", os_name="Windows AMD64", cuda_build=False), CFG)
    assert any("download.pytorch.org" in n for n in p.notes)


def test_mps_profile() -> None:
    p = recommend(hw("mps"), CFG)
    assert p.device == "mps" and not p.live_half


def test_workers_capped_by_cores() -> None:
    assert recommend(hw("cpu", cores=2), CFG).train_workers == 1
    assert recommend(hw("cpu", cores=32), CFG).train_workers == CFG["max_workers"]


def test_model_is_smallest_and_fps_capped() -> None:
    p = recommend(hw("cuda", vram=8), CFG)
    assert p.model.endswith("n.pt")
    assert p.live_fps_cap == 25


def test_apply_auto() -> None:
    assert apply_auto("auto") and apply_auto("") and apply_auto(None)
    assert not apply_auto("cpu")
