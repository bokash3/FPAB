"""Vein extraction with the Maximum Curvature method (Miura et al., 2007).

Per ROI (128x128):
  1. normalise to zero mean and unit variance;
  2. Gaussian-derivative filters at scale sigma along 0, 90, 45 and 135 degrees;
  3. curvature k = f'' / (1 + f'^2)^(3/2);
  4. along every row, column and diagonal, each run of positive curvature scores (maximum curvature) x (width)
     at its maximum; the four directions are summed;
  5. connection filter C_d = min(max(V[+1], V[+2]), max(V[-1], V[-2])), G = maximum over the four directions;
  6. binarisation at the median of the positive values of G.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np


def _kernel(sigma: float, order: int) -> np.ndarray:
    """1-D Gaussian (derivative) kernel, identical to scipy.ndimage.gaussian_filter (truncate = 4)."""
    r = int(4.0 * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    phi = np.exp(-0.5 * x * x / sigma ** 2)
    phi /= phi.sum()
    if order == 1:
        phi = -x / sigma ** 2 * phi
    elif order == 2:
        phi = (x * x - sigma ** 2) / sigma ** 4 * phi
    return phi[::-1].copy()


def _gderiv(f, sigma, oy, ox):
    return cv2.sepFilter2D(f, cv2.CV_64F, _kernel(sigma, ox), _kernel(sigma, oy), borderType=cv2.BORDER_REFLECT)


def _score_rows(K: np.ndarray) -> np.ndarray:
    """Every row of K is one profile; each run of K > 0 scores max x width at its first maximum."""
    R, L = K.shape
    pos = K > 0
    out = np.zeros(R * L)
    if not pos.any():
        return out.reshape(R, L)
    start = pos & ~np.concatenate([np.zeros((R, 1), bool), pos[:, :-1]], 1)
    rid = np.cumsum(start.ravel()) * pos.ravel()
    idx = np.flatnonzero(rid)
    ids, vals = rid[idx], K.ravel()[idx]
    bounds = np.flatnonzero(np.diff(np.concatenate(([0], ids))))
    mx = np.maximum.reduceat(vals, bounds)
    width = np.diff(np.concatenate((bounds, [len(ids)])))
    run_of = np.repeat(np.arange(len(bounds)), width)
    first = np.flatnonzero(vals == mx[run_of])
    _, keep = np.unique(run_of[first], return_index=True)
    sel = first[keep]
    out[idx[sel]] = mx[run_of[sel]] * width[run_of[sel]]
    return out.reshape(R, L)


_DIAG: dict = {}


def _diag_index(H, W):
    if (H, W) not in _DIAG:
        L = min(H, W)
        rows, cols = [], []
        for o in range(-(H - 1), W):
            r = np.arange(max(0, -o), min(H, W - o))
            c = r + o
            rows.append(np.pad(r, (0, L - len(r)), constant_values=-1))
            cols.append(np.pad(c, (0, L - len(c)), constant_values=-1))
        _DIAG[(H, W)] = (np.array(rows), np.array(cols))
    return _DIAG[(H, W)]


def _score_diag(K):
    rr, cc = _diag_index(*K.shape)
    m = rr >= 0
    P = np.zeros(rr.shape)
    P[m] = K[rr[m], cc[m]]
    S = _score_rows(P)
    V = np.zeros_like(K)
    V[rr[m], cc[m]] = S[m]
    return V


def max_curvature(img: np.ndarray, sigma: float, border: int = 2) -> np.ndarray:
    """Maximum Curvature response G (float64, same size as img). `border` pixels at the edge are set to 0."""
    f = img.astype(np.float64)
    f = (f - f.mean()) / (f.std() + 1e-6)
    p = int(math.ceil(3 * sigma))
    f = cv2.copyMakeBorder(f, p, p, p, p, cv2.BORDER_REFLECT)
    fx, fy = _gderiv(f, sigma, 0, 1), _gderiv(f, sigma, 1, 0)
    fxx, fyy, fxy = _gderiv(f, sigma, 0, 2), _gderiv(f, sigma, 2, 0), _gderiv(f, sigma, 1, 1)
    r2 = math.sqrt(2.0)
    d1 = [fx, fy, (fx + fy) / r2, (fx - fy) / r2]
    d2 = [fxx, fyy, (fxx + 2 * fxy + fyy) / 2, (fxx - 2 * fxy + fyy) / 2]
    k = [b / (1 + a ** 2) ** 1.5 for a, b in zip(d1, d2)]
    V = _score_rows(k[0]) + _score_rows(k[1].T).T + _score_diag(k[2]) + _score_diag(k[3][::-1])[::-1]
    H, W = V.shape
    P = np.pad(V, 2)

    def sh(dy, dx):
        return P[2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
    G = np.max([np.minimum(np.maximum(sh(dy, dx), sh(2 * dy, 2 * dx)), np.maximum(sh(-dy, -dx), sh(-2 * dy, -2 * dx)))
                for dy, dx in ((0, 1), (1, 0), (1, 1), (-1, 1))], axis=0)
    G = G[p:-p, p:-p]
    if border:
        G[:border] = G[-border:] = 0
        G[:, :border] = G[:, -border:] = 0
    return G


def binary_veins(img: np.ndarray, sigma: float) -> np.ndarray:
    G = max_curvature(img, sigma)
    pos = G[G > 0]
    thr = np.median(pos) if pos.size else 0
    return (G > thr).astype(np.uint8)


def _job(args):
    return binary_veins(*args)


def extract(crops: np.ndarray, sigma: float, workers: int = 2) -> np.ndarray:
    """Binary vein maps for a stack of ROI crops (N x 128 x 128)."""
    with ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(_job, [(c, sigma) for c in crops], chunksize=16)))
