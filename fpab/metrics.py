"""Verification metrics. Scores: higher = more likely genuine. All rates are returned in percent.

EER            operating point where FMR equals FNMR, found by sweeping every score as threshold
FNMR@FMR       FNMR at the threshold of the largest accepted set whose FMR does not exceed the target
weighted       the same metrics with comparison weights (used by the cluster bootstrap)
"""
from __future__ import annotations

import numpy as np


def eer(gen, imp) -> float:
    gen, imp = np.asarray(gen, float), np.asarray(imp, float)
    s = np.concatenate([gen, imp])
    y = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    y = y[np.argsort(-s, kind="mergesort")]
    tpr, far = np.cumsum(y) / len(gen), np.cumsum(1 - y) / len(imp)
    k = np.argmin(np.abs(far - (1 - tpr)))
    return 100 * (far[k] + 1 - tpr[k]) / 2


def weighted(order: np.ndarray, labels: np.ndarray, w: np.ndarray, fmrs=(1e-3,)) -> np.ndarray:
    """[EER, FNMR@fmr...] for comparisons sorted by descending score (`order`), with weights `w`."""
    l, ww = labels[order], w[order]
    tp, fp = np.cumsum(ww * l), np.cumsum(ww * ~l)
    tpr, far = tp / tp[-1], fp / fp[-1]
    j = np.argmin(np.abs(far - (1 - tpr)))
    out = [100 * (far[j] + 1 - tpr[j]) / 2]
    for f in fmrs:
        out.append(100 * (1 - tpr[max(np.searchsorted(far, f, side="right") - 1, 0)]))
    return np.array(out)


def rates(scores: np.ndarray, labels: np.ndarray, fmrs=(1e-3,)) -> np.ndarray:
    """Unweighted [EER, FNMR@fmr...]."""
    labels = labels.astype(bool)
    return weighted(np.argsort(-scores, kind="mergesort"), labels, np.ones(len(labels)), fmrs)


def fnmr_at_quantile(gen, imp, fmr: float) -> float:
    """FNMR with the threshold at the (1 - fmr) quantile of the impostor scores (error-versus-discard analyses)."""
    return 100 * float(np.mean(np.asarray(gen) < np.quantile(imp, 1 - fmr)))


def eer_threshold(gen, imp) -> float:
    t = np.sort(np.r_[gen, imp])
    fnmr = np.searchsorted(np.sort(gen), t) / len(gen)
    fmr = 1 - np.searchsorted(np.sort(imp), t) / len(imp)
    return t[np.argmin(np.abs(fnmr - fmr))]


def cllr(llr: np.ndarray, labels: np.ndarray) -> float:
    """Log-likelihood-ratio cost in bits (Brummer and du Preez, 2006)."""
    g, i = llr[labels], llr[~labels]
    return 0.5 * (np.mean(np.logaddexp(0, -g)) + np.mean(np.logaddexp(0, i))) / np.log(2)


def cllr_min(llr: np.ndarray, labels: np.ndarray) -> float:
    """C_llr after optimal monotone (isotonic) recalibration."""
    from sklearn.isotonic import IsotonicRegression
    p = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(llr, labels.astype(float)).predict(llr)
    pg = labels.mean()
    return cllr(np.log(p / (1 - p)) - np.log(pg / (1 - pg)), labels)


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def rank_corr(a, b) -> float:
    """Spearman correlation via ranks without tie averaging (used for the face-quality EDC table)."""
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
