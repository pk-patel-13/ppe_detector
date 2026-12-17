"""Tests for the label format and editing logic in src/label_tool.py (no window, no OpenCV)."""

from pathlib import Path

import pytest

from label_tool import Editor, box_at, corner_at, count_changes, format_labels, label_path, parse_labels, qa_sample


def test_parse_and_format_roundtrip():
    text = "0 0.500000 0.500000 0.250000 0.500000\n1 0.100000 0.200000 0.050000 0.100000\n"
    boxes = parse_labels(text, 1280, 720)
    assert boxes[0] == (0, pytest.approx(480), pytest.approx(180), pytest.approx(800), pytest.approx(540))
    assert format_labels(boxes, 1280, 720) == text


def test_format_clips_to_image_and_orders_corners():
    assert format_labels([(2, 700, 400, -50, 100)], 640, 480) == "2 0.500000 0.520833 1.000000 0.625000\n"
    assert format_labels([], 640, 480) == ""


def test_box_at_prefers_smallest_box():
    boxes = [(0, 0, 0, 400, 400), (1, 100, 100, 150, 150)]
    assert box_at(boxes, 120, 120) == 1
    assert box_at(boxes, 300, 300) == 0
    assert box_at(boxes, 500, 500) is None


def test_corner_at():
    box = (0, 100, 100, 300, 400)
    assert corner_at(box, 295, 405, 12) == (3, 4)
    assert corner_at(box, 200, 250, 12) is None


def test_editor_draw_select_reclass_resize_delete():
    editor = Editor()
    editor.load([])
    editor.set_class(1)
    editor.press(10, 10); editor.move(60, 80); editor.release(60, 80)
    assert editor.boxes == [(1, 10, 10, 60, 80)] and editor.selected == 0

    editor.press(200, 200); editor.release(201, 201)  # click on empty space deselects, adds nothing
    assert editor.selected is None and len(editor.boxes) == 1

    editor.press(30, 30); editor.release(30, 30)  # click selects
    assert editor.selected == 0
    editor.set_class(2)
    assert editor.boxes[0][0] == 2

    editor.press(60, 80); editor.move(100, 120); editor.release(100, 120)  # drag the corner
    assert editor.boxes == [(2, 10, 10, 100, 120)]

    editor.delete_selected()
    assert editor.boxes == [] and editor.selected is None


def test_count_changes():
    before = "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n2 0.3 0.3 0.1 0.1\n"
    after = "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.2 0.2\n1 0.9 0.9 0.1 0.1\n"  # one moved, one deleted, one added
    assert count_changes(before, after) == {"boxes_before": 3, "changed": 2, "added": 0, "deleted": 0}
    assert count_changes(before, before) == {"boxes_before": 3, "changed": 0, "added": 0, "deleted": 0}
    assert count_changes("", "0 0.5 0.5 0.2 0.2\n") == {"boxes_before": 0, "changed": 0, "added": 1, "deleted": 0}
    assert count_changes("0 0.5 0.5 0.2 0.2\n", "") == {"boxes_before": 1, "changed": 0, "added": 0, "deleted": 1}


def test_qa_sample_is_fixed_and_sized():
    images = [Path(f"f{i:03d}.jpg") for i in range(100)]
    sample = qa_sample(images, 0.1, 0)
    assert len(sample) == 10 and sample == qa_sample(images, 0.1, 0) and sample == sorted(sample)
    assert len(qa_sample(images[:3], 0.1, 0)) == 1


def test_label_path():
    assert label_path(Path("data/labeled/own/images/train/a.jpg")) == Path("data/labeled/own/labels/train/a.txt")
    assert label_path(Path("data/test_own/images/a.jpg")) == Path("data/test_own/labels/a.txt")
