"""Unit tests for src/rules.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rules import (  # noqa: E402
    Box,
    RulesConfig,
    evaluate_frame,
    helmet_on_person,
    load_config,
    vest_on_person,
)

CFG = RulesConfig()
# Person box 100 px wide, 300 px tall, top-left at (100, 100).
PERSON = Box(100, 100, 200, 400, "person", 0.9)


def box_at(cx: float, cy: float, label: str, size: float = 20, conf: float = 0.9) -> Box:
    h = size / 2
    return Box(cx - h, cy - h, cx + h, cy + h, label, conf)


def test_helmet_on_head_counts() -> None:
    assert helmet_on_person(box_at(150, 120, "helmet"), PERSON, CFG)


def test_helmet_at_waist_does_not_count() -> None:
    # Helmet carried at the hip: centre at 60% of person height.
    assert not helmet_on_person(box_at(150, 280, "helmet"), PERSON, CFG)


def test_helmet_slightly_above_box_counts() -> None:
    # Centre 5% of person height above the top edge (tolerance is 10%).
    assert helmet_on_person(box_at(150, 85, "helmet"), PERSON, CFG)


def test_helmet_far_above_box_does_not_count() -> None:
    assert not helmet_on_person(box_at(150, 40, "helmet"), PERSON, CFG)


def test_helmet_outside_person_width_does_not_count() -> None:
    assert not helmet_on_person(box_at(260, 120, "helmet"), PERSON, CFG)


def test_vest_on_torso_counts() -> None:
    assert vest_on_person(box_at(150, 200, "vest", size=80), PERSON, CFG)


def test_vest_on_legs_does_not_count() -> None:
    # Centre at 90% of person height.
    assert not vest_on_person(box_at(150, 370, "vest"), PERSON, CFG)


def test_vest_band_edges_inclusive() -> None:
    top = 100 + 0.2 * 300
    bottom = 100 + 0.75 * 300
    assert vest_on_person(box_at(150, top, "vest"), PERSON, CFG)
    assert vest_on_person(box_at(150, bottom, "vest"), PERSON, CFG)


def test_degenerate_person_box() -> None:
    flat = Box(100, 100, 200, 100, "person")
    assert not helmet_on_person(box_at(150, 100, "helmet"), flat, CFG)
    assert not vest_on_person(box_at(150, 100, "vest"), flat, CFG)


def test_evaluate_frame_compliant_and_missing() -> None:
    other = Box(300, 100, 400, 400, "person", 0.9)
    dets = [
        PERSON,
        box_at(150, 120, "helmet"),
        box_at(150, 220, "vest", size=80),
        other,
        box_at(350, 220, "vest", size=80),  # vest only, no helmet
    ]
    a, b = evaluate_frame(dets, CFG)
    assert a.compliant and a.missing == []
    assert not b.compliant and b.missing == ["helmet"]


def test_low_confidence_boxes_are_ignored() -> None:
    dets = [PERSON, box_at(150, 120, "helmet", conf=0.1), box_at(150, 220, "vest", 80)]
    (s,) = evaluate_frame(dets, CFG)
    assert s.missing == ["helmet"]


def test_low_confidence_person_is_skipped() -> None:
    weak = Box(100, 100, 200, 400, "person", 0.1)
    assert evaluate_frame([weak], CFG) == []


def test_no_people_no_statuses() -> None:
    assert evaluate_frame([box_at(150, 120, "helmet")], CFG) == []


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        RulesConfig(vest_band_top=0.8, vest_band_bottom=0.5)
    with pytest.raises(ValueError):
        RulesConfig(helmet_top_fraction=0.0)
    with pytest.raises(ValueError):
        RulesConfig(n_frames=0)


def test_repo_config_loads() -> None:
    cfg = load_config(ROOT / "configs/rules.yaml")
    assert abs(cfg.helmet_top_fraction - 1 / 3) < 1e-3
    assert cfg.vest_band_top < cfg.vest_band_bottom
    assert cfg.n_frames == 15
    assert set(cfg.min_conf) >= {"person", "helmet", "vest"}
