from __future__ import absolute_import, division, print_function

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score

from src.common import progress_bar
from src.training import run_batch


def safe_binary_metrics(labels, preds):
    if len(labels) == 0:
        return 0.0, 0.0
    acc = accuracy_score(labels, preds)
    f_score = f1_score(labels, preds, average="weighted", zero_division=0)
    return acc, f_score


DEFAULT_CLASS7_THRESHOLDS = np.asarray(
    [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64
)


def validate_class7_thresholds(thresholds):
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (6,) or not np.all(np.diff(thresholds) > 0):
        raise ValueError("class7_thresholds must contain six strictly increasing values.")
    return thresholds


def threshold_decode(values, thresholds):
    thresholds = validate_class7_thresholds(thresholds)
    return np.searchsorted(thresholds, np.asarray(values), side="right") - 3


def compute_metrics(preds, labels, class7_thresholds=None):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    thresholds = validate_class7_thresholds(
        DEFAULT_CLASS7_THRESHOLDS if class7_thresholds is None else class7_thresholds
    )
    non_zeros = np.array([i for i, label in enumerate(labels) if label != 0])

    mae = np.mean(np.absolute(preds - labels))
    if len(preds[non_zeros]) > 1 and np.std(preds[non_zeros]) > 0 and np.std(labels[non_zeros]) > 0:
        corr = pearsonr(preds[non_zeros], labels[non_zeros])[0]
    else:
        corr = 0.0

    non_zero_preds = preds[non_zeros]
    non_zero_labels = labels[non_zeros]
    # t3 is the shared boundary between -1 and 0 for both binary metrics.
    binary_cut = thresholds[2]
    acc_non0, f_score_non0 = safe_binary_metrics(
        threshold_decode(non_zero_labels, thresholds) >= 0,
        threshold_decode(non_zero_preds, thresholds) >= 0,
    )
    acc_all, f_score_all = safe_binary_metrics(
        threshold_decode(labels, thresholds) >= 0,
        threshold_decode(preds, thresholds) >= 0,
    )
    class7_preds = threshold_decode(preds, thresholds)
    class7_labels = threshold_decode(labels, thresholds)
    acc_7 = accuracy_score(class7_labels, class7_preds)
    return {
        "mae": mae,
        "corr": corr,
        "accNon0": acc_non0,
        "f_scoreNon0": f_score_non0,
        "accAll": acc_all,
        "f_scoreAll": f_score_all,
        "ACC7": acc_7,
        "class7_thresholds": thresholds.tolist(),
        "binary_threshold": float(binary_cut),
    }


def evaluate(model, data_loader, device, desc, show_progress=True, return_outputs=False, class7_thresholds=None):
    model.eval()
    losses = []
    preds = []
    labels = []
    with torch.no_grad():
        iterator = data_loader
        if show_progress:
            iterator = progress_bar(data_loader, desc=desc, leave=False, position=1)
        for batch in iterator:
            loss, logits, label_ids = run_batch(model, batch, device)
            losses.append(loss.detach().cpu().item())
            preds.extend(logits.detach().cpu().view(-1).numpy().tolist())
            labels.extend(label_ids.detach().cpu().view(-1).numpy().tolist())
    metrics = compute_metrics(preds, labels, class7_thresholds=class7_thresholds)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    if return_outputs:
        return metrics, {
            "predictions": np.asarray(preds, dtype=np.float32),
            "labels": np.asarray(labels, dtype=np.float32),
        }
    return metrics


def format_metrics(prefix, metrics):
    keys = ["loss", "mae", "corr", "accNon0", "f_scoreNon0", "accAll", "f_scoreAll", "ACC7"]
    return ", ".join("{}_{}:{:.6f}".format(prefix, key, metrics[key]) for key in keys if key in metrics)


def compute_selection_score(metrics):
    # Head10 checkpoint selection: 25% Acc2 Non0, 25% F1 Non0, 50% ACC7.
    return float(
        0.25 * metrics["accNon0"]
        + 0.25 * metrics["f_scoreNon0"]
        + 0.50 * metrics["ACC7"]
    )
