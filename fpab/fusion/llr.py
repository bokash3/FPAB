"""Quality-conditioned likelihood-ratio fusion (Eqs. 7-10).

Each trait m is modelled separately by a class-balanced logistic regression (L2, inverse regularisation strength 1)
on cubic B-spline bases (six uniform knots over the calibration range, eight bases per variable, constant
extrapolation) of the standardised score s and comparison quality q:

    no quality   LLR_m(s)    = f_m(s)                                   (Eq. 7)
    additive     LLR_m(s, q) = f_m(s) + g_m(q)                          (Eq. 8, 16 coefficients)
    tensor       LLR_m(s, q) = f_m(s) + g_m(q) + sum_ij b_ij B_i(s) C_j(q) (Eq. 9, 80 coefficients)

Because the classes are balanced, the fitted logit estimates the log-likelihood ratio. The fused score is the sum
over the two traits (Eq. 10), which the independence of the traits within a virtual subject justifies. Knots,
degree and regularisation are fixed a priori. Models are fitted on calibration data outside Pool B.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _spline():
    return SplineTransformer(n_knots=6, degree=3)


class TensorSpline:
    """Score bases, quality bases and their products (one or more quality inputs)."""

    def __init__(self, nq: int = 1):
        self.nq = nq

    def fit(self, X, y=None):
        self.a = _spline().fit(X[:, :1])
        self.b = [_spline().fit(X[:, 1 + k:2 + k]) for k in range(self.nq)]
        return self

    def transform(self, X):
        A = self.a.transform(X[:, :1])
        out = [A]
        for k, b in enumerate(self.b):
            Bq = b.transform(X[:, 1 + k:2 + k])
            out += [Bq, (A[:, :, None] * Bq[:, None, :]).reshape(len(X), -1)]
        return np.concatenate(out, 1)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_params(self, deep=True):
        return {"nq": self.nq}

    def set_params(self, **k):
        self.nq = k.get("nq", self.nq)
        return self


KINDS = ("noq", "add", "ten", "ten2")


def fit(X: np.ndarray, y: np.ndarray, kind: str):
    """X: (n, 1) scores for 'noq'; (n, 2) score and quality for 'add'/'ten'; (n, 3) for 'ten2' (two quality inputs)."""
    feat = {"noq": _spline(), "add": _spline(), "ten": TensorSpline(1), "ten2": TensorSpline(2)}[kind]
    m = make_pipeline(StandardScaler(), feat, LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000))
    m.fit(X, y)
    return m


def llr(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "booster_"):
        return model.predict(X, raw_score=True)
    p = np.clip(model.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_monotone_gbm(X: np.ndarray, y: np.ndarray):
    """Alternative per-trait model: LightGBM on (s, q), monotone increasing in s, class-balanced (raw log-odds)."""
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                           monotone_constraints=[1, 0], is_unbalance=True, verbose=-1)
    return m.fit(X, y)


def trait_models(s: np.ndarray, q: np.ndarray, y: np.ndarray, kind: str):
    """(model without quality, model with quality) for one trait. kind: 'add', 'ten' or 'gbm'."""
    m0 = fit(s[:, None], y, "noq")
    m1 = fit_monotone_gbm(np.c_[s, q], y) if kind == "gbm" else fit(np.c_[s, q], y, kind)
    return m0, m1
