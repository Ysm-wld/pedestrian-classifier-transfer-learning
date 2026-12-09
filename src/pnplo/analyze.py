"""Turn runs/ into results/: a summary table, significance tests and figures.

Every number in the README comes from the files this module writes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, mcnemar, summarize

LABELS = {
    "hog_svm": "HOG + linear SVM",
    "vgg16_linear_probe": "VGG16 features + logistic regression",
    "small_cnn": "Small CNN (from scratch)",
    "mobilenetv2_finetune": "MobileNetV2 fine-tuned",
    "vgg16_finetune": "VGG16 fine-tuned",
}
ORDER = list(LABELS)


def load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    for f in sorted(runs_dir.glob("*/result.json")):
        r = json.loads(f.read_text())
        r["run_id"] = f.parent.name
        r["proba"] = np.load(f.parent / "test_proba.npy")
        runs.append(r)
    return runs


def _test_labels(runs_dir: Path) -> np.ndarray:
    caches = sorted((runs_dir / "_cache").glob("test_*.npz"))
    return np.load(caches[0])["y"]


def summary_table(runs: list[dict], protocol: str = "stop_on_val") -> pd.DataFrame:
    rows = []
    for r in runs:
        if r["protocol"] != protocol:
            continue
        t = r["test"]
        rows.append({
            "model": r["model"], "seed": r["seed"], "accuracy": t["accuracy"],
            "balanced_accuracy": t["balanced_accuracy"],
            "false_pedestrian_rate": t["false_pedestrian_rate"], "miss_rate": t["miss_rate"],
            "val_accuracy": r["val"]["accuracy"], "epochs": r.get("epochs_run"),
            "best_epoch": r.get("best_epoch"), "params": r["params"],
            "trainable_params": r["trainable_params"], "latency_ms": r["latency_ms"],
            "train_seconds": r["train_seconds"],
        })
    df = pd.DataFrame(rows)
    agg = df.groupby("model").agg(
        runs=("seed", "count"),
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
        acc_min=("accuracy", "min"), acc_max=("accuracy", "max"),
        bal_acc_mean=("balanced_accuracy", "mean"),
        fpr_mean=("false_pedestrian_rate", "mean"), miss_mean=("miss_rate", "mean"),
        val_acc_mean=("val_accuracy", "mean"), best_epoch_mean=("best_epoch", "mean"),
        params=("params", "first"), trainable_params=("trainable_params", "first"),
        latency_ms=("latency_ms", "median"), train_minutes=("train_seconds", "mean"),
    )
    agg["train_minutes"] = agg["train_minutes"] / 60
    return agg.reindex([m for m in ORDER if m in agg.index]), df


def ensemble_pred(runs: list[dict], model: str, protocol: str = "stop_on_val") -> np.ndarray:
    """Seed-averaged probabilities → one prediction per crop (used for CIs and McNemar)."""
    ps = [r["proba"] for r in runs if r["model"] == model and r["protocol"] == protocol]
    return np.mean(ps, axis=0).argmax(1)


def analyze(runs_dir: Path, out_dir: Path, data_dir: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    y = _test_labels(runs_dir)
    agg, per_run = summary_table(runs)
    per_run.to_csv(out_dir / "per_run.csv", index=False)
    agg.to_csv(out_dir / "summary.csv")
    models = list(agg.index)

    # Seed-averaged ("ensemble") predictions with bootstrap CIs.
    ens = {}
    for m in models:
        pred = ensemble_pred(runs, m)
        s = summarize(y, pred)
        lo, hi = bootstrap_ci(y, pred, "accuracy")
        flo, fhi = bootstrap_ci(y, pred, "false_pedestrian_rate")
        ens[m] = {**s, "accuracy_ci95": [lo, hi], "false_pedestrian_ci95": [flo, fhi]}
    (out_dir / "seed_ensemble.json").write_text(json.dumps(ens, indent=2))

    # Pairwise McNemar tests between models (seed-averaged predictions).
    tests = []
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            t = mcnemar(y, ensemble_pred(runs, a), ensemble_pred(runs, b))
            tests.append({"a": a, "b": b, **t})
    pd.DataFrame(tests).to_csv(out_dir / "mcnemar.csv", index=False)

    # The leak: same seeds, same model, early stopping on Val vs on Test.
    leak = []
    for r in runs:
        if r["protocol"] != "stop_on_test":
            continue
        honest = next((h for h in runs if h["model"] == r["model"] and h["seed"] == r["seed"]
                       and h["protocol"] == "stop_on_val"), None)
        if honest:
            leak.append({"seed": r["seed"], "stop_on_val": honest["test"]["accuracy"],
                         "stop_on_test": r["test"]["accuracy"],
                         "epochs_val": honest["best_epoch"], "epochs_test": r["best_epoch"]})
    if leak:
        pd.DataFrame(leak).to_csv(out_dir / "leak.csv", index=False)

    _figures(runs, agg, ens, y, out_dir, models)
    if data_dir is not None and (runs_dir / "_cache").exists():
        _error_gallery(runs, runs_dir, out_dir)
    print(agg.round(4).to_string())


def _figures(runs, agg, ens, y, out_dir: Path, models) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [LABELS[m] for m in models]

    # 1. Accuracy with 95 % CIs, and false-pedestrian rate.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    pos = np.arange(len(models))
    acc = [ens[m]["accuracy"] for m in models]
    ci = np.array([ens[m]["accuracy_ci95"] for m in models])
    axes[0].barh(pos, acc, xerr=[np.array(acc) - ci[:, 0], ci[:, 1] - np.array(acc)],
                 color="#4C78A8", capsize=3)
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_xlabel("Test accuracy (seed-averaged, 95 % bootstrap CI)")
    fpr = [ens[m]["false_pedestrian_rate"] for m in models]
    fci = np.array([ens[m]["false_pedestrian_ci95"] for m in models])
    axes[1].barh(pos, fpr, xerr=[np.array(fpr) - fci[:, 0], fci[:, 1] - np.array(fpr)],
                 color="#E45756", capsize=3)
    axes[1].set_xlabel("Look-alikes called 'person' (lower is better)")
    axes[0].set_yticks(pos, names)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close(fig)

    # 2. Accuracy vs latency (the deployment trade-off).
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in models:
        ax.scatter(agg.loc[m, "latency_ms"], ens[m]["accuracy"], s=60)
        ax.annotate(LABELS[m], (agg.loc[m, "latency_ms"], ens[m]["accuracy"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("CPU latency per crop, ms (log scale)")
    ax.set_ylabel("Test accuracy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)

    # 3. Training curves for the trained models (seed 0).
    trained = [r for r in runs if "history" in r and r["seed"] == 0]
    if trained:
        fig, axes = plt.subplots(1, len(trained), figsize=(3.6 * len(trained), 3), sharey=True)
        for ax, r in zip(np.atleast_1d(axes), trained, strict=True):
            ax.plot(r["history"]["loss"], label="train")
            ax.plot(r["history"]["val_loss"], label="monitored split")
            ax.axvline(r["best_epoch"] - 1, ls="--", c="grey", lw=1)
            title = LABELS[r["model"]] + ("\n(stopped on TEST)" if r["protocol"] == "stop_on_test"
                                          else "")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("epoch")
        np.atleast_1d(axes)[0].set_ylabel("loss")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=150)
        plt.close(fig)


def _error_gallery(runs, runs_dir: Path, out_dir: Path, n: int = 8) -> None:
    """Crops the best model gets wrong: look-alikes it calls 'person' and people it misses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache = sorted((runs_dir / "_cache").glob("test_*.npz"))[0]
    z = np.load(cache)
    x, y = z["x"], z["y"]
    best = max({r["model"] for r in runs if r["protocol"] == "stop_on_val"},
               key=lambda m: np.mean(ensemble_pred(runs, m) == y))
    pred = ensemble_pred(runs, best)
    fp = np.where((y == 0) & (pred == 1))[0][:n]
    fn = np.where((y == 1) & (pred == 0))[0][:n]
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.8))
    for row, idx, title in ((0, fp, "look-alike → 'person'"), (1, fn, "person → 'look-alike'")):
        for j in range(n):
            ax = axes[row, j]
            ax.axis("off")
            if j < len(idx):
                ax.imshow(x[idx[j]])
        axes[row, 0].set_title(title, fontsize=9, loc="left")
    fig.suptitle(f"Errors of {LABELS[best]} on the test set", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "errors.png", dpi=150)
    plt.close(fig)
