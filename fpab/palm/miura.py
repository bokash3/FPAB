"""Miura matching of binary vein maps (Miura et al., 2004).

score = max over shifts (dx, dy) of N / (|P| + |G_shift|), where P is the central (H-2s)x(W-2s) region of the
probe map, G_shift the gallery window at the shift (|dx|, |dy| <= s = 8, i.e. 17x17 shifts), N the number of
overlapping vein pixels and |.| the number of vein pixels. The score lies in [0, 0.5].
"""
from __future__ import annotations

import numpy as np

SHIFT = 8


def similarity(probe: np.ndarray, gallery: np.ndarray, s: int = SHIFT) -> np.ndarray:
    """Miura scores (rows: probe maps, columns: gallery maps). The shift that maximises the overlap N is kept."""
    G = gallery.astype(np.float32)
    H, W = probe.shape[1:]
    hp, wp = H - 2 * s, W - 2 * s
    P = probe[:, s:s + hp, s:s + wp].reshape(len(probe), -1).astype(np.float32)
    sp = P.sum(1, keepdims=True)
    bestN = np.zeros((len(P), len(G)), np.float32)
    bestD = np.ones_like(bestN)
    for t0 in range(2 * s + 1):
        for s0 in range(2 * s + 1):
            M = G[:, t0:t0 + hp, s0:s0 + wp].reshape(len(G), -1)
            N = P @ M.T
            up = N > bestN
            bestN = np.where(up, N, bestN)
            bestD = np.where(up, sp + M.sum(1)[None], bestD)
    return bestN / np.maximum(bestD, 1.0)


def similarity_surface(probe: np.ndarray, gallery: np.ndarray, s: int = SHIFT):
    """Maximum score over the shifts and the peak sharpness z = (best - mean) / SD of the 17x17 score surface.

    The surface is the ratio N / (|P| + |G_shift|) at every shift; its maximum can differ slightly from
    `similarity`, which keeps the shift with the largest overlap.
    """
    G = gallery.astype(np.float32)
    H, W = probe.shape[1:]
    hp, wp = H - 2 * s, W - 2 * s
    P = probe[:, s:s + hp, s:s + wp].reshape(len(probe), -1).astype(np.float32)
    sp = P.sum(1, keepdims=True)
    best = np.zeros((len(P), len(G)), np.float32)
    s1 = np.zeros_like(best)
    s2 = np.zeros_like(best)
    n = 0
    for t0 in range(2 * s + 1):
        for s0 in range(2 * s + 1):
            M = G[:, t0:t0 + hp, s0:s0 + wp].reshape(len(G), -1)
            v = (P @ M.T) / np.maximum(sp + M.sum(1)[None], 1.0)
            best = np.maximum(best, v)
            s1 += v
            s2 += v * v
            n += 1
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 1e-12))
    return best, (best - mu) / sd


def similarity_blocks(probe: np.ndarray, gallery: np.ndarray, block: int = 150) -> np.ndarray:
    """`similarity` computed in row blocks (for large probe sets)."""
    return np.vstack([similarity(probe[i:i + block], gallery) for i in range(0, len(probe), block)])
