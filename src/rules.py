"""PPE compliance rules.

The detector only reports what is *present* (person, helmet, vest). This module
decides, per person box, whether a helmet and a vest are worn, using simple
geometric rules whose thresholds live in ``configs/rules.yaml``:

* a helmet counts if its centre lies inside the person box horizontally and in
  the top ``helmet_top_fraction`` of the person box vertically (or at most
  ``helmet_above_tolerance`` of the box height above its top edge);
* a vest counts if its centre lies inside the person box horizontally and
  between ``vest_band_top`` and ``vest_band_bottom`` (fractions of the person
  box height, measured from the top).

Temporal smoothing (a violation must persist N frames) and tracking belong to
Phase 3 and are not implemented here.

Run ``python src/rules.py --help`` for a small CLI that checks a JSON file of
detections.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import yaml

PERSON = "person"
HELMET = "helmet"
VEST = "vest"


@dataclass(frozen=True)
class Box:
    """An axis-aligned detection box in pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    conf: float = 1.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True)
class RulesConfig:
    """Thresholds for the compliance rules. Load with :func:`load_config`."""

    helmet_top_fraction: float = 1.0 / 3.0
    helmet_above_tolerance: float = 0.1
    vest_band_top: float = 0.2
    vest_band_bottom: float = 0.75
    min_conf: dict[str, float] = field(
        default_factory=lambda: {PERSON: 0.4, HELMET: 0.35, VEST: 0.35}
    )
    n_frames: int = 15

    def __post_init__(self) -> None:
        if not 0.0 < self.helmet_top_fraction <= 1.0:
            raise ValueError("helmet_top_fraction must be in (0, 1]")
        if self.helmet_above_tolerance < 0.0:
            raise ValueError("helmet_above_tolerance must be >= 0")
        if not 0.0 <= self.vest_band_top < self.vest_band_bottom <= 1.0:
            raise ValueError("need 0 <= vest_band_top < vest_band_bottom <= 1")
        if self.n_frames < 1:
            raise ValueError("n_frames must be >= 1")


@dataclass(frozen=True)
class PersonStatus:
    """Compliance result for one person box."""

    person: Box
    has_helmet: bool
    has_vest: bool

    @property
    def compliant(self) -> bool:
        return self.has_helmet and self.has_vest

    @property
    def missing(self) -> list[str]:
        out = []
        if not self.has_helmet:
            out.append(HELMET)
        if not self.has_vest:
            out.append(VEST)
        return out


def load_config(path: str | Path) -> RulesConfig:
    """Read a rules YAML file (see ``configs/rules.yaml``) into a :class:`RulesConfig`."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    defaults = RulesConfig()
    min_conf = {**defaults.min_conf, **(raw.get("min_conf") or {})}
    return RulesConfig(
        helmet_top_fraction=float(raw.get("helmet_top_fraction", defaults.helmet_top_fraction)),
        helmet_above_tolerance=float(
            raw.get("helmet_above_tolerance", defaults.helmet_above_tolerance)
        ),
        vest_band_top=float(raw.get("vest_band_top", defaults.vest_band_top)),
        vest_band_bottom=float(raw.get("vest_band_bottom", defaults.vest_band_bottom)),
        min_conf={k: float(v) for k, v in min_conf.items()},
        n_frames=int(raw.get("n_frames", defaults.n_frames)),
    )


def _inside_x(item: Box, person: Box) -> bool:
    cx, _ = item.center
    return person.x1 <= cx <= person.x2


def helmet_on_person(helmet: Box, person: Box, cfg: RulesConfig) -> bool:
    """True if the helmet centre is within the person's width and top band."""
    if person.height <= 0 or not _inside_x(helmet, person):
        return False
    _, cy = helmet.center
    rel_y = (cy - person.y1) / person.height
    # A helmet can poke slightly above a tight person box, so allow its centre a
    # small distance above the box top (helmet_above_tolerance x person height).
    return -cfg.helmet_above_tolerance <= rel_y <= cfg.helmet_top_fraction


def vest_on_person(vest: Box, person: Box, cfg: RulesConfig) -> bool:
    """True if the vest centre is within the person's width and torso band."""
    if person.height <= 0 or not _inside_x(vest, person):
        return False
    _, cy = vest.center
    rel_y = (cy - person.y1) / person.height
    return cfg.vest_band_top <= rel_y <= cfg.vest_band_bottom


def _keep(boxes: Iterable[Box], label: str, cfg: RulesConfig) -> list[Box]:
    thr = cfg.min_conf.get(label, 0.0)
    return [b for b in boxes if b.label == label and b.conf >= thr]


def evaluate_frame(detections: Sequence[Box], cfg: RulesConfig) -> list[PersonStatus]:
    """Check every confident person box in one frame.

    Args:
        detections: all boxes from the detector for one frame.
        cfg: rule thresholds.

    Returns:
        One :class:`PersonStatus` per person box above its confidence threshold,
        in input order. A helmet or vest may satisfy more than one overlapping
        person (known v1 limit; tracking in Phase 3 reduces the impact).
    """
    people = _keep(detections, PERSON, cfg)
    helmets = _keep(detections, HELMET, cfg)
    vests = _keep(detections, VEST, cfg)
    return [
        PersonStatus(
            person=p,
            has_helmet=any(helmet_on_person(h, p, cfg) for h in helmets),
            has_vest=any(vest_on_person(v, p, cfg) for v in vests),
        )
        for p in people
    ]


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Check PPE compliance for a JSON list of boxes "
        '([{"x1":..,"y1":..,"x2":..,"y2":..,"label":"person","conf":0.9}, ...]).'
    )
    parser.add_argument("detections", type=Path, help="JSON file with one frame of boxes")
    parser.add_argument("--config", type=Path, default=Path("configs/rules.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    boxes = [Box(**d) for d in json.loads(args.detections.read_text(encoding="utf-8"))]
    for i, s in enumerate(evaluate_frame(boxes, cfg)):
        state = "OK" if s.compliant else "MISSING " + ", ".join(s.missing)
        print(f"person {i}: {state}")


if __name__ == "__main__":
    _main()
