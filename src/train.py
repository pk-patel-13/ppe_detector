"""Fine-tune a pretrained Ultralytics YOLO detector on the 3-class PPE dataset.

All hyperparameters live in ``configs/train.yaml``; CLI flags override a few of
them for quick experiments. After training, the metrics of the best checkpoint
(validated by the trainer on the val split) are written to ``<run_dir>/metrics.json`` for the phase report.

Examples::

    python src/train.py --smoke            # 2 epochs on 10% of the data, pipeline check
    python src/train.py                    # full baseline run from configs/train.yaml
    python src/train.py --model yolo26s.pt --name baseline_s
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_data_yaml(data_yaml: Path, out_dir: Path) -> Path:
    """Write a copy of the data YAML whose ``path`` is absolute and return it.

    Ultralytics resolves a relative ``path`` against its global datasets_dir,
    not the repo, so we pin it here to keep runs reproducible on any machine.
    """
    cfg = load_yaml(data_yaml)
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    # `train` may be one folder or a list of folders (public + own frames).
    for folder in cfg["train"] if isinstance(cfg["train"], list) else [cfg["train"]]:
        if not (root / folder).exists():
            raise FileNotFoundError(f"{root / folder} not found; run src/prepare_data.py (and src/split_own.py) first")
    cfg["path"] = str(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "data_resolved.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def build_train_args(
    cfg: dict[str, Any], args: argparse.Namespace, profile: Any | None = None
) -> dict[str, Any]:
    """Merge configs/train.yaml, the hardware profile and CLI overrides into ``YOLO.train`` kwargs.

    Precedence, lowest first: train.yaml, smoke section (with --smoke), hardware
    profile for any value left as ``auto``, explicit CLI flags.
    """
    train = dict(cfg["train"])
    if args.smoke:
        train.update(cfg.get("smoke", {}))
    if profile is not None:
        auto = {"device": profile.device, "batch": profile.train_batch,
                "workers": profile.train_workers, "amp": profile.amp}
        for key, val in auto.items():
            if train.get(key) in (None, "", "auto"):
                train[key] = val
    for key in ("epochs", "batch", "imgsz", "device", "fraction", "name"):
        val = getattr(args, key)
        if val is not None:
            train[key] = val
    train["project"] = str((REPO_ROOT / train.get("project", "runs/detect")).resolve())
    return train


def summarize(metrics: Any, names: dict[int, str]) -> dict[str, Any]:
    """Extract the report numbers from an Ultralytics ``DetMetrics`` object."""
    box = metrics.box
    out: dict[str, Any] = {
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "speed_ms_per_img": {k: float(v) for k, v in metrics.speed.items()},
        "per_class_mAP50": {},
    }
    for i, cls_idx in enumerate(box.ap_class_index):
        out["per_class_mAP50"][names[int(cls_idx)]] = float(box.ap50[i])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on the PPE dataset.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/train.yaml")
    parser.add_argument("--model", help="pretrained weights, e.g. yolo26n.pt (overrides config)")
    parser.add_argument("--smoke", action="store_true", help="short run on a data subset (see config)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--fraction", type=float, help="fraction of train images to use")
    parser.add_argument("--device", help="'auto' (default), 'cpu', 'mps', '0' for first GPU")
    parser.add_argument("--name", help="run name under runs/detect/")
    args = parser.parse_args()

    from ultralytics import YOLO  # imported late so --help works without torch loaded

    import hardware

    cfg = load_yaml(args.config)
    model_name = args.model or cfg["model"]
    if (REPO_ROOT / model_name).is_file():  # own checkpoint given relative to the repo root
        model_name = str(REPO_ROOT / model_name)
    hw = hardware.detect()
    profile = hardware.recommend(hw, hardware.load_config())
    print(f"[hardware] {hw.accelerator} ({hw.name}) -> device={profile.device}")
    for note in profile.notes:
        print(f"[hardware] note: {note}")
    train_args = build_train_args(cfg, args, profile)
    data_yaml = resolve_data_yaml(REPO_ROOT / cfg["data"], Path(train_args["project"]) / "_data")

    print(f"[train] model={model_name} data={data_yaml}")
    print(f"[train] args={json.dumps(train_args, default=str)}")
    model = YOLO(model_name)
    t0 = time.time()
    results = model.train(data=str(data_yaml), **train_args)
    train_minutes = (time.time() - t0) / 60.0

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    # The trainer already validated best.pt at the end of training; reuse it.
    if hasattr(results, "box"):
        metrics, names = results, model.names
    else:  # fallback for Ultralytics versions that return None from train()
        val_model = YOLO(str(best))
        metrics = val_model.val(data=str(data_yaml), imgsz=train_args.get("imgsz", 640),
                                device=train_args.get("device"), plots=False)
        names = val_model.names
    summary = summarize(metrics, names)
    summary.update(
        hardware=f"{hw.accelerator}: {hw.name}",
        model=model_name,
        train_minutes=round(train_minutes, 2),
        train_args=train_args,
        weights=str(best.relative_to(REPO_ROOT) if best.is_relative_to(REPO_ROOT) else best),
    )
    (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mAP50", "mAP50_95", "precision", "recall")}, indent=2))
    print(f"[done] metrics -> {save_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
