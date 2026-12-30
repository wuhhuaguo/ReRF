"""Calibration-set threshold selection, Tail Recall, AUROC/AUPRC, and paired unit-level bootstrap."""
from typing import Dict, Sequence
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def calibrate_thresholds_95spec(y_cal: np.ndarray, p_cal: np.ndarray, target_spec: float = 0.95) -> np.ndarray:
    """Fix per-label thresholds at the target_spec quantile of negative calibration predictions."""
    num_classes = y_cal.shape[1]
    thresholds = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        neg_scores = p_cal[y_cal[:, c] == 0, c]
        thresholds[c] = float(np.quantile(neg_scores, target_spec)) if neg_scores.size else 0.5
    return thresholds


def evaluate_predictions(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    tail_indices: Sequence[int],
    target_spec: float = 0.95,
) -> Dict[str, float]:
    """Compute Tail Recall, Tail Specificity, Macro AUROC, and Macro AUPRC."""
    thresholds = calibrate_thresholds_95spec(y_cal, p_cal, target_spec=target_spec)
    preds_bin = (p_test >= thresholds[None, :]).astype(np.int32)

    tail_recalls, tail_specs = [], []
    for c in tail_indices:
        yt, pb = y_test[:, c], preds_bin[:, c]
        pos_mask, neg_mask = (yt == 1), (yt == 0)
        if pos_mask.any():
            tail_recalls.append(float((pb[pos_mask] == 1).mean()))
        if neg_mask.any():
            tail_specs.append(float((pb[neg_mask] == 0).mean()))

    aurocs = [roc_auc_score(y_test[:, c], p_test[:, c]) for c in range(y_test.shape[1]) if len(np.unique(y_test[:, c])) > 1]
    auprcs = [average_precision_score(y_test[:, c], p_test[:, c]) for c in range(y_test.shape[1]) if y_test[:, c].sum() > 0]

    return {
        "tail_recall": float(np.mean(tail_recalls)) * 100.0,
        "tail_specificity": float(np.mean(tail_specs)) * 100.0,
        "macro_auroc": float(np.mean(aurocs)) * 100.0,
        "macro_auprc": float(np.mean(auprcs)) * 100.0,
    }


def paired_unit_bootstrap(
    y_test: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    thr_a: np.ndarray,
    thr_b: np.ndarray,
    unit_ids: np.ndarray,
    tail_indices: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired patient/image-level bootstrap 95% CI for Tail Recall difference (A - B, in pp)."""
    rng = np.random.default_rng(seed)
    unique_units = np.unique(unit_ids)
    unit_to_rows = [np.where(unit_ids == u)[0] for u in unique_units]

    bin_a = (pred_a >= thr_a[None, :]).astype(np.int32)
    bin_b = (pred_b >= thr_b[None, :]).astype(np.int32)

    def _tail_rec(yb, pb):
        return float(np.mean([(pb[yb[:, c] == 1, c] == 1).mean() for c in tail_indices if (yb[:, c] == 1).any()])) * 100.0

    obs_diff = _tail_rec(y_test, bin_a) - _tail_rec(y_test, bin_b)
    diffs = np.empty(n_resamples, dtype=np.float64)
    n_u = len(unique_units)
    for b in range(n_resamples):
        chosen = rng.integers(0, n_u, size=n_u)
        rows = np.concatenate([unit_to_rows[i] for i in chosen])
        diffs[b] = _tail_rec(y_test[rows], bin_a[rows]) - _tail_rec(y_test[rows], bin_b[rows])

    return {
        "obs_diff_pp": obs_diff,
        "ci95_low_pp": float(np.percentile(diffs, 2.5)),
        "ci95_high_pp": float(np.percentile(diffs, 97.5)),
        "prob_positive": float((diffs > 0.0).mean()) * 100.0,
    }
