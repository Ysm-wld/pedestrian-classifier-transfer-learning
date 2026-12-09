"""One run = one model × one seed × one protocol. Each run writes runs/<id>/result.json and the
per-crop test predictions, and is skipped if that file already exists (resumable study)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import CropSet
from .metrics import summarize


@dataclass
class Data:
    train: CropSet
    val: CropSet
    test: CropSet


def _save(out: Path, result: dict, proba: np.ndarray) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "test_proba.npy", proba.astype(np.float32))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _latency_ms(predict, x: np.ndarray, n: int = 100) -> float:
    """Median single-crop CPU latency after warm-up."""
    for i in range(5):
        predict(x[i : i + 1])
    times = []
    for i in range(min(n, len(x))):
        t0 = time.perf_counter()
        predict(x[i : i + 1])
        times.append(1000 * (time.perf_counter() - t0))
    return float(np.median(times))


def train_keras(name: str, seed: int, data: Data, out: Path, *, stop_on: str = "val",
                epochs: int = 20, batch_size: int = 32) -> dict:
    """Train a Keras model. stop_on="val" is the proper protocol; stop_on="test" reproduces the
    original notebook, which early-stopped on (and kept the best weights for) the test set."""
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    import keras
    import tensorflow as tf

    from .models import BUILDERS

    keras.utils.set_random_seed(seed)
    size = data.train.x.shape[1]
    model = BUILDERS[name](size, seed)
    model.compile(optimizer=keras.optimizers.Adam(), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    monitor = data.val if stop_on == "val" else data.test

    def schedule(epoch, lr):  # the course project's schedule: constant, then exponential decay
        return lr if epoch < 10 else float(lr * np.exp(-0.1))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.LearningRateScheduler(schedule),
    ]
    t0 = time.perf_counter()
    hist = model.fit(
        data.train.x.astype("float32"), data.train.y,
        validation_data=(monitor.x.astype("float32"), monitor.y),
        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=2, shuffle=True,
    )
    train_s = time.perf_counter() - t0
    proba = model.predict(data.test.x.astype("float32"), batch_size=64, verbose=0)
    val_pred = model.predict(data.val.x.astype("float32"), batch_size=64, verbose=0).argmax(1)
    fn = tf.function(lambda x: model(x, training=False))
    result = {
        "model": name, "seed": seed, "protocol": f"stop_on_{stop_on}",
        "epochs_run": len(hist.history["loss"]),
        "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
        "train_seconds": round(train_s, 1),
        "params": int(model.count_params()),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "latency_ms": round(_latency_ms(lambda b: fn(b.astype("float32")), data.test.x), 2),
        "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
        "val": summarize(data.val.y, val_pred),
        "test": summarize(data.test.y, proba.argmax(1)),
    }
    keras.backend.clear_session()
    return _save(out, result, proba)


def _select_c(make, fit_x, fit_y, val_x, val_y, grid):
    """Pick C on the validation split only."""
    best = None
    for c in grid:
        clf = make(c).fit(fit_x, fit_y)
        acc = float(np.mean(clf.predict(val_x) == val_y))
        if best is None or acc > best[1]:
            best = (c, acc)
    return best


def hog_svm(data: Data, out: Path, seed: int = 0) -> dict:
    """Classic pedestrian features: HOG (Dalal & Triggs) on grayscale crops + linear SVM."""
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    from skimage.color import rgb2gray
    from skimage.feature import hog
    from skimage.transform import resize
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    def feats(x):
        return np.stack([
            hog(resize(rgb2gray(im), (128, 128), anti_aliasing=True), orientations=9,
                pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
            for im in x
        ])

    t0 = time.perf_counter()
    ftr, fva, fte = feats(data.train.x), feats(data.val.x), feats(data.test.x)

    def make(c):
        return make_pipeline(StandardScaler(), LinearSVC(C=c, max_iter=20000, random_state=seed))

    c, val_acc = _select_c(make, ftr, data.train.y, fva, data.val.y, [1e-4, 1e-3, 1e-2, 1e-1, 1])
    clf = make(c).fit(ftr, data.train.y)
    pred = clf.predict(fte)
    result = {
        "model": "hog_svm", "seed": seed, "protocol": "stop_on_val", "C": c,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "params": int(clf[-1].coef_.size + 1), "trainable_params": int(clf[-1].coef_.size + 1),
        "latency_ms": round(_latency_ms(lambda b: clf.predict(feats(b)), data.test.x), 2),
        "val": {"accuracy": val_acc}, "test": summarize(data.test.y, pred),
    }
    return _save(out, result, np.eye(2)[pred])


def vgg_linear_probe(data: Data, out: Path, seed: int = 0) -> dict:
    """Frozen ImageNet VGG16 features + logistic regression: transfer learning without training
    any network weights."""
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    import keras
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .models import vgg16_feature_extractor

    keras.utils.set_random_seed(seed)
    size = data.train.x.shape[1]
    fx = vgg16_feature_extractor(size)
    t0 = time.perf_counter()

    def feats(x):
        return fx.predict(x.astype("float32"), batch_size=64, verbose=0)

    ftr, fva, fte = feats(data.train.x), feats(data.val.x), feats(data.test.x)

    def make(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))

    c, val_acc = _select_c(make, ftr, data.train.y, fva, data.val.y, [1e-3, 1e-2, 1e-1, 1, 10])
    clf = make(c).fit(ftr, data.train.y)
    proba = clf.predict_proba(fte)
    fx_fn = tf.function(lambda x: fx(x, training=False))  # same timing path as trained models
    result = {
        "model": "vgg16_linear_probe", "seed": seed, "protocol": "stop_on_val", "C": c,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "params": int(fx.count_params() + clf[-1].coef_.size + 1),
        "trainable_params": int(clf[-1].coef_.size + 1),
        "latency_ms": round(_latency_ms(
            lambda b: clf.predict(fx_fn(b.astype("float32")).numpy()), data.test.x), 2),
        "val": {"accuracy": val_acc}, "test": summarize(data.test.y, proba.argmax(1)),
    }
    keras.backend.clear_session()
    return _save(out, result, proba)
