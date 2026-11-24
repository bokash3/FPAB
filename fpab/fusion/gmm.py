"""Quality-conditioned Gaussian-mixture likelihood ratio (Nandakumar et al., 2008).

Per trait, class-conditional densities of the standardised (score) or (score, quality) are Gaussian mixtures with
full covariance; the number of components (1-6) is chosen by BIC. LLR = log p(x | genuine) - log p(x | impostor).
"""
from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def fit_bic(X: np.ndarray, seed: int = 0) -> GaussianMixture:
    best = None
    for k in range(1, 7):
        g = GaussianMixture(k, covariance_type="full", reg_covar=1e-4, random_state=seed, n_init=1, max_iter=300).fit(X)
        b = g.bic(X)
        if best is None or b < best[0]:
            best = (b, g)
    return best[1]


class GMMLR:
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.gen, self.imp = fit_bic(Z[y == 1]), fit_bic(Z[y == 0])
        self.components = (self.gen.n_components, self.imp.n_components)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = self.sc.transform(X)
        return self.gen.score_samples(Z) - self.imp.score_samples(Z)
