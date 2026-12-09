"""Classification metrics with the dataset's real concern in mind: person-like objects
(statues, mannequins, scarecrows, robots) mistaken for pedestrians are false positives."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

PERSON, LOOKALIKE = 1, 0


def summarize(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    person, look = y_true == PERSON, y_true == LOOKALIKE
    tp = int(np.sum(person & (y_pred == PERSON)))
    fp = int(np.sum(look & (y_pred == PERSON)))
    fn = int(np.sum(person & (y_pred == LOOKALIKE)))
    tn = int(np.sum(look & (y_pred == LOOKALIKE)))
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "n": int(len(y_true)),
        "accuracy": (tp + tn) / max(len(y_true), 1),
        "balanced_accuracy": (recall + specificity) / 2,
        "false_pedestrian_rate": fp / max(tn + fp, 1),  # look-alikes called "person"
        "miss_rate": fn / max(tp + fn, 1),  # real people called "look-alike"
        "precision_person": precision,
        "f1_person": 2 * precision * recall / max(precision + recall, 1e-12),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy", n_boot: int = 2000, seed: int = 0):
    """95 % percentile bootstrap CI over test crops."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    vals = [summarize(y_true[i], y_pred[i])[metric] for i in idx]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the crops where exactly one of two classifiers is right."""
    y_true = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    only_a, only_b = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p)}
