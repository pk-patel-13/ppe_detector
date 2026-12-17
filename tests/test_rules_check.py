"""Tests for the scoring logic in src/rules_check.py (no model, no window)."""

from rules import Box, RulesConfig
from rules_check import check_frame, iou, read_boxes, row_box, summarize

CFG = RulesConfig()
PERSON_ROW = {"frame": "a.jpg", "person_id": "0", "x1": "100", "y1": "100", "x2": "200", "y2": "400"}


def row(helmet: str, vest: str) -> dict[str, str]:
    return {**PERSON_ROW, "helmet_worn": helmet, "vest_worn": vest}


PERSON = Box(100, 100, 200, 400, "person")
HELMET_ON_HEAD = Box(130, 100, 170, 140, "helmet")
HELMET_IN_HAND = Box(180, 300, 220, 340, "helmet")
VEST_ON_TORSO = Box(110, 180, 190, 300, "vest")


def test_worn_gear_agrees_with_truth():
    result = check_frame([row("1", "1")], [PERSON, HELMET_ON_HEAD, VEST_ON_TORSO], CFG)[0]
    assert result == {"frame": "a.jpg", "person_id": "0", "found": True, "helmet_ok": True, "vest_ok": True}


def test_helmet_in_hand_is_not_worn():
    result = check_frame([row("0", "1")], [PERSON, HELMET_IN_HAND, VEST_ON_TORSO], CFG)[0]
    assert result["helmet_ok"] and result["vest_ok"]
    wrong = check_frame([row("1", "1")], [PERSON, HELMET_IN_HAND, VEST_ON_TORSO], CFG)[0]
    assert not wrong["helmet_ok"] and wrong["vest_ok"]


def test_missed_person_counts_as_wrong():
    shifted = Box(400, 100, 500, 400, "person")
    result = check_frame([row("0", "0")], [shifted], CFG)[0]
    assert result["found"] is False and not result["helmet_ok"] and not result["vest_ok"]
    assert check_frame([row("0", "0")], [], CFG)[0]["found"] is False


def test_low_confidence_person_is_not_found():
    weak = Box(100, 100, 200, 400, "person", conf=0.1)
    assert check_frame([row("0", "0")], [weak], CFG)[0]["found"] is False


def test_summarize():
    results = [
        {"found": True, "helmet_ok": True, "vest_ok": True},
        {"found": True, "helmet_ok": False, "vest_ok": True},
        {"found": False, "helmet_ok": False, "vest_ok": False},
        {"found": True, "helmet_ok": True, "vest_ok": True},
    ]
    summary = summarize(results)
    assert summary["people"] == 4 and summary["person_found"] == 3
    assert summary["helmet_correct"] == 2 and summary["vest_correct"] == 3 and summary["both_correct"] == 2
    assert summary["both_correct_share"] == 0.5
    assert summarize([])["both_correct_share"] == 0.0


def test_read_boxes_and_iou(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.5 0.5\n1 0.5 0.3 0.1 0.1\n")
    boxes = read_boxes(label, 400, 200)
    assert [b.label for b in boxes] == ["person", "helmet"]
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (100, 50, 300, 150)
    assert read_boxes(tmp_path / "missing.txt", 400, 200) == []
    assert iou(boxes[0], boxes[0]) == 1.0
    assert iou(Box(0, 0, 10, 10, "person"), Box(20, 20, 30, 30, "person")) == 0.0
    assert row_box(PERSON_ROW | {"helmet_worn": "", "vest_worn": ""}) == Box(100, 100, 200, 400, "person")
