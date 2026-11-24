"""Palm-vein sample quality, sample utility and a utility-trained quality model.

Primary measure (Arican et al., 2024): Frangi vesselness V (sigmas 2, 3, 4; dark ridges) normalised by its maximum;
Shannon entropy of a 16-bin histogram in each of the 16 blocks of 32x32 pixels; quality = share of blocks with
entropy above one bit. Six further measures are evaluated (palm-vein validity table) together with the background
fraction of the ROI. Utility of a sample is its mean Miura score against the other samples of the same hand
(the other session for VERA), following ISO/IEC 29794-1.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import frangi

from .veins import max_curvature

BLOCK = 32


def frangi_response(crop: np.ndarray) -> np.ndarray:
    return frangi(crop.astype(np.float64) / 255.0, sigmas=[2, 3, 4], black_ridges=True)


def block_entropies(v: np.ndarray) -> np.ndarray:
    e = []
    for i in range(0, v.shape[0], BLOCK):
        for j in range(0, v.shape[1], BLOCK):
            h, _ = np.histogram(v[i:i + BLOCK, j:j + BLOCK], bins=16, range=(0, 1))
            p = h[h > 0] / h.sum()
            e.append(-(p * np.log2(p)).sum())
    return np.array(e)


def frangi_block_entropy(crop: np.ndarray) -> float:
    """Primary palm-vein quality q_V(x) (Eq. 4)."""
    v = frangi_response(crop)
    v = v / (v.max() + 1e-12)
    return float((block_entropies(v) > 1.0).mean())


def vein_cnr(crop: np.ndarray, veins: np.ndarray) -> float:
    """Vein contrast-to-noise ratio inside the Maximum Curvature vein mask."""
    c = crop.astype(np.float64)
    d = cv2.GaussianBlur(c, (0, 0), 6) - c
    return float((d[veins > 0].mean() - d[veins == 0].mean()) / (d[veins == 0].std() + 1e-6)) if veins.any() else 0.0


MEASURES = ["Frangi block entropy", "Frangi block entropy, continuous", "Frangi block entropy, dataset scale",
            "Frangi top-10% response", "Vein contrast-to-noise ratio", "Laplacian sharpness", "Global contrast"]


def all_measures(crops: np.ndarray, veins: np.ndarray) -> dict[str, np.ndarray]:
    """The seven palm-vein quality measures for a set of ROIs (one dataset)."""
    F = np.stack([frangi_response(c) for c in crops])
    scale = np.quantile(F.max((1, 2)), 0.5)          # dataset-wide scale: median of the per-image maxima
    M = {
        MEASURES[0]: np.array([(block_entropies(f / (f.max() + 1e-12)) > 1.0).mean() for f in F]),
        MEASURES[1]: np.array([block_entropies(f / (f.max() + 1e-12)).mean() for f in F]),
        MEASURES[2]: np.array([(block_entropies(np.clip(f / scale, 0, 1)) > 1.0).mean() for f in F]),
        MEASURES[3]: np.array([np.quantile(f, 0.9) for f in F]),
        MEASURES[4]: np.array([vein_cnr(c, v) for c, v in zip(crops, veins)]),
        MEASURES[5]: np.array([cv2.Laplacian(c.astype(np.float64), cv2.CV_64F).var() for c in crops]),
        MEASURES[6]: crops.reshape(len(crops), -1).std(1),
    }
    return M


def background_fraction(crops: np.ndarray, dark: int = 30) -> np.ndarray:
    return (crops.reshape(len(crops), -1) < dark).mean(1)


# ----------------------------------------------------------------------------- utility
def utility(S: np.ndarray, hands: np.ndarray, sessions: np.ndarray, cross_session: bool) -> np.ndarray:
    """U(x): mean of the symmetrised Miura score of x against the other samples of its hand (Eq. 5).

    S: Miura scores among all samples of a dataset (rows: probe, columns: gallery).
    """
    S = (S + S.T) / 2
    n = len(hands)
    U = np.zeros(n)
    for k in range(n):
        m = (hands == hands[k]) & (np.arange(n) != k)
        if cross_session:
            m &= sessions != sessions[k]
        U[k] = S[k, m].mean()
    return U


def standardised_utility(S: np.ndarray, hands: np.ndarray, sessions: np.ndarray, cross_session: bool) -> np.ndarray:
    """U_std(x) = (mean genuine - mean impostor) / SD impostor (against all samples of other hands)."""
    S = (S + S.T) / 2
    n = len(hands)
    U = np.zeros(n)
    for k in range(n):
        cross = (sessions != sessions[k]) if cross_session else np.ones(n, bool)
        g = S[k, (hands == hands[k]) & (np.arange(n) != k) & cross]
        i = S[k, (hands != hands[k]) & cross]
        U[k] = (g.mean() - i.mean()) / i.std()
    return U


# ----------------------------------------------------------------------------- utility-trained quality model
UTILITY_FEATURES = ["vein_top10", "vein_pos_frac", "frangi_block_share", "frangi_ent_mean", "frangi_ent_std", "frangi_mean",
                    "contrast", "brightness", "laplacian_var", "grad_mean", "clip_frac", "illum_imbalance"]
UTILITY_GBM = dict(n_estimators=200, num_leaves=7, learning_rate=0.05, min_child_samples=10, subsample=0.9, subsample_freq=1,
                   colsample_bytree=0.9, deterministic=True, force_row_wise=True, n_jobs=1, random_state=0, verbose=-1)


def utility_features(crop: np.ndarray, sigma: float) -> list[float]:
    c = crop.astype(np.float64)
    G = max_curvature(c, sigma)
    pos = G[G > 0]
    top = np.sort(pos)[-max(1, int(0.1 * pos.size)):] if pos.size else np.zeros(1)
    v = frangi_response(crop)
    v = v / (v.max() + 1e-12)
    ent = block_entropies(v)
    gy, gx = np.gradient(c)
    return [top.mean(), pos.size / c.size, float((ent > 1).mean()), ent.mean(), ent.std(), v.mean(), c.std(), c.mean(),
            cv2.Laplacian(c, cv2.CV_64F).var(), np.hypot(gx, gy).mean(), float((c > 245).mean() + (c < 10).mean()),
            float(np.abs(c[:, :64].mean() - c[:, 64:].mean()) + np.abs(c[:64].mean() - c[64:].mean()))]


def fit_utility_model(X: np.ndarray, target: np.ndarray, hands: np.ndarray):
    """LightGBM regressor of the standardised utility; returns (model, hand-grouped 5-fold out-of-fold predictions)."""
    import lightgbm as lgb
    hs = np.array(sorted(set(hands)))
    rng = np.random.default_rng(0)
    fold = dict(zip(rng.permutation(hs), np.arange(len(hs)) % 5))
    oof = np.zeros(len(X))
    for f in range(5):
        te = np.array([fold[h] == f for h in hands])
        oof[te] = lgb.LGBMRegressor(**UTILITY_GBM).fit(X[~te], target[~te]).predict(X[te])
    return lgb.LGBMRegressor(**UTILITY_GBM).fit(X, target), oof


# ----------------------------------------------------------------------------- hand-crafted palm quality (GBM baselines)
def _rms_contrast(img):
    x = img.astype(np.float64)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


def _gabor_clarity(img):
    x = img.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    r = [cv2.filter2D(x, -1, cv2.getGaborKernel((15, 15), s, t, 8.0, 0.5, 0, ktype=cv2.CV_32F))
         for t in np.linspace(0, np.pi, 4, endpoint=False) for s in (2.0, 4.0)]
    return float(np.mean(np.abs(np.max(np.stack(r), 0))))


def _orientation_entropy(img, n_bins=8):
    x = img.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    h, _ = np.histogram(ang.ravel(), bins=np.linspace(0, np.pi, n_bins + 1), weights=mag.ravel())
    if h.sum() < 1e-9:
        return 0.0
    p = h / h.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) / np.log2(n_bins)


def handcrafted_quality(crops: dict[str, np.ndarray]) -> dict[str, float]:
    """Geometric mean of RMS contrast and mean Gabor response (each divided by its 95th percentile over `crops`
    and clipped to [0, 1]) and the gradient-orientation entropy (in [0, 1])."""
    ids = sorted(crops)
    c = np.array([_rms_contrast(crops[s]) for s in ids])
    v = np.array([_gabor_clarity(crops[s]) for s in ids])
    g = np.array([_orientation_entropy(crops[s]) for s in ids])
    c = np.clip(c / np.percentile(c, 95), 0, 1)
    v = np.clip(v / np.percentile(v, 95), 0, 1)
    q = np.cbrt(np.maximum(c, 1e-6) * np.maximum(v, 1e-6) * np.maximum(g, 1e-6))
    return dict(zip(ids, map(float, q)))
