"""Tests for the by-session split and the manifest in src/split_own.py."""

import pytest

from split_own import (SplitError, choose_sessions, copy_split, manifest_lines, plan_split, session_images,
                       verify_manifest)


def test_choose_sessions_lands_closest_to_target():
    counts = {"a": 60, "b": 45, "c": 80, "d": 55, "e": 70}
    assert choose_sessions(counts, 100, 3) == ["b", "d"]  # 45 + 55 = 100


def test_choose_sessions_tie_prefers_fewer_then_alphabetical():
    assert choose_sessions({"x": 50, "y": 50, "z": 100}, 100, 2) == ["z"]
    assert choose_sessions({"b": 40, "a": 40}, 40, 1) == ["a"]


def test_plan_puts_every_session_on_exactly_one_side():
    counts = {"s1": 75, "s2": 80, "s3": 30, "s4": 70, "s5": 45}
    plan = plan_split(counts, 100, 0.15)
    assigned = plan["test"] + plan["val"] + plan["train"]
    assert sorted(assigned) == sorted(counts)
    assert len(assigned) == len(set(assigned))
    assert plan["test"] and plan["val"] and plan["train"]
    assert sum(counts[s] for s in plan["test"]) == 100  # s3 + s4


def test_plan_is_deterministic_regardless_of_dict_order():
    counts = {"s1": 75, "s2": 80, "s3": 30, "s4": 70}
    assert plan_split(counts, 100, 0.15) == plan_split(dict(reversed(counts.items())), 100, 0.15)


def test_plan_val_is_the_session_closest_to_the_share():
    plan = plan_split({"big1": 100, "big2": 90, "small": 30, "t": 100}, 100, 0.15, test_sessions=["t"])
    assert plan == {"test": ["t"], "val": ["small"], "train": ["big1", "big2"]}


def test_plan_needs_three_sessions_and_ignores_empty_ones():
    with pytest.raises(SplitError):
        plan_split({"a": 100, "b": 100}, 100, 0.15)
    with pytest.raises(SplitError):
        plan_split({"a": 100, "b": 100, "empty": 0}, 100, 0.15)


def test_plan_rejects_bad_fixed_test_sessions():
    counts = {"a": 50, "b": 50, "c": 50}
    with pytest.raises(SplitError):
        plan_split(counts, 100, 0.15, test_sessions=["nope"])
    with pytest.raises(SplitError):
        plan_split(counts, 100, 0.15, test_sessions=["a", "b"])


def make_sessions(root, spec):
    for name, n in spec.items():
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(n):
            (folder / f"{name}_{i:05d}.jpg").write_bytes(f"{name}-{i}".encode())
        (folder / "session.json").write_text("{}")


def test_copy_and_manifest_roundtrip(tmp_path):
    raw = tmp_path / "data" / "raw" / "own"
    make_sessions(raw, {"a": 3, "b": 2})
    images = session_images(raw)
    assert {k: len(v) for k, v in images.items()} == {"a": 3, "b": 2}

    test_images = tmp_path / "data" / "test_own" / "images"
    copied = copy_split(images, ["a"], test_images, tmp_path / "data" / "test_own" / "labels")
    assert len(copied) == 3 and (tmp_path / "data" / "test_own" / "labels").is_dir()
    assert len(list(raw.rglob("*.jpg"))) == 5  # raw is untouched

    manifest = tmp_path / "manifest.txt"
    lines = manifest_lines(copied, tmp_path)
    assert lines == sorted(lines) and lines[0].split("  ")[1].startswith("data/test_own/images/")
    manifest.write_text("\n".join(lines) + "\n")
    assert verify_manifest(manifest, tmp_path, test_images) == []

    copied[0].write_bytes(b"tampered")
    copied[1].unlink()
    (test_images / "extra.jpg").write_bytes(b"new")
    problems = verify_manifest(manifest, tmp_path, test_images)
    assert sorted(p.split(":")[0] for p in problems) == ["changed", "missing", "not in manifest"]


def test_session_images_missing_folder(tmp_path):
    with pytest.raises(SplitError):
        session_images(tmp_path / "nope")
