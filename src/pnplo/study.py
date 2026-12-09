"""The full study: every model on the same crops, the same augmentation and the same budget.

Runs are resumable: a run whose result.json exists is skipped, so the study can be stopped and
restarted at any point."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

from .data import load_cached
from .experiment import Data, hog_svm, train_keras, vgg_linear_probe

SEEDS = (0, 1, 2)
TRAINED = ("small_cnn", "mobilenetv2_finetune", "vgg16_finetune")


def plan(seeds=SEEDS, leak: bool = True) -> list[tuple[str, str, int, str]]:
    """(run_id, model, seed, stop_on) for every run in the study."""
    runs = [("hog_svm", "hog_svm", 0, "val"),
            ("vgg16_linear_probe", "vgg16_linear_probe", 0, "val")]
    for model in TRAINED:
        runs += [(f"{model}_s{s}", model, s, "val") for s in seeds]
    if leak:  # the course notebook's protocol: early stopping watches the test set
        runs += [(f"vgg16_finetune_stopontest_s{s}", "vgg16_finetune", s, "test") for s in seeds]
    return runs


def load_data(data_dir: Path, size: int, cache_dir: Path) -> Data:
    splits = ("Train", "Val", "Test")
    return Data(*(load_cached(data_dir, split, size, cache_dir) for split in splits))


def run_study(data_dir: Path, runs_dir: Path, *, size: int = 140, epochs: int = 20,
              seeds=SEEDS, leak: bool = True, only: list[str] | None = None) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(data_dir, size, runs_dir / "_cache")
    counts = {name: {"crops": int(len(s.y)), "person": int(s.y.sum()),
                     "person_like": int(len(s.y) - s.y.sum()), "images": len(set(s.image.tolist())),
                     "dropped_boxes": int(s.dropped)}
              for name, s in (("train", data.train), ("val", data.val), ("test", data.test))}
    import tensorflow as tf

    (runs_dir / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "image_size": size, "max_epochs": epochs, "splits": counts,
    }, indent=2))
    print(json.dumps(counts, indent=2), flush=True)

    for run_id, model, seed, stop_on in plan(seeds, leak):
        if only and not any(run_id.startswith(o) for o in only):
            continue
        out = runs_dir / run_id
        done = (out / "result.json").exists()
        print(f"[{time.strftime('%H:%M:%S')}] {run_id}: {'cached' if done else 'running'}",
              flush=True)
        if model == "hog_svm":
            r = hog_svm(data, out, seed)
        elif model == "vgg16_linear_probe":
            r = vgg_linear_probe(data, out, seed)
        else:
            r = train_keras(model, seed, data, out, stop_on=stop_on, epochs=epochs)
        t = r["test"]
        print(f"    test acc {t['accuracy']:.4f}  false-pedestrian {t['false_pedestrian_rate']:.4f}"
              f"  miss {t['miss_rate']:.4f}", flush=True)
