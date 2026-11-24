"""Baselines trained inside the chimeric set: sum rule, logistic regression and gradient-boosted trees (GBM).

Training split
  comparison-level  a random half of all comparisons of a pairing (not stratified by class; the same permutation,
                    seed 0, in every pairing) trains the models, the other half tests them
  subject-disjoint  half A / half B of the virtual subjects (see protocol.py): trained on comparisons whose probe and
                    enrolled subjects are both in half A, tested on those with both in half B (the common test set);
                    comparisons across the halves are not used

Scores are z-normalised with the statistics of the training comparisons. LogReg (L2, C = 1) and GBM (LightGBM:
200 trees, 15 leaves, learning rate 0.05, at least 20 samples per leaf, feature subsampling 0.9, random seed 0)
use the two normalised scores; GBM+q also uses the face and palm-vein comparison qualities, each the mean of the
probe and enrolment sample qualities. The models output a fused score for every comparison of the pairing.
"""
from __future__ import annotations

import numpy as np

from .. import protocol as P


def zscore(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    mu, sd = float(np.mean(ref)), float(np.std(ref))
    return np.zeros_like(x) if sd < 1e-9 else (x - mu) / sd


def gbm():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=20,
                              subsample=0.9, colsample_bytree=0.9, random_state=0, verbose=-1)


def logreg_scores(X, y, train):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[train])
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(X[train]), y[train])
    return clf.decision_function(sc.transform(X))


def gbm_scores(X, y, train):
    clf = gbm().fit(X[train], y[train])
    return clf.predict_proba(X)[:, list(clf.classes_).index(1)]


def run_pairing(dataset: str, seed: int, face_emb: dict, face_q: dict, palm_S: np.ndarray, palm_index: dict,
                palm_q: dict, split: str) -> dict:
    """Learned baselines of one pairing. Returns scores over the comparisons kept by the split, in the training order
    (genuine comparisons first), with their keys and the test mask."""
    F = P.face_records(dataset, seed)
    R = P.palm_records(dataset)
    keys = P.runner_keys(dataset, seed)
    sF, sV, qF, qV = [], [], [], []
    for i, t, j, e in keys:
        fq, fe = F[i]["test"][t], F[j]["enrollment"][e]
        pq, pe = R[i]["test"][t], R[j]["enrollment"][e]
        sF.append(float(face_emb[fe] @ face_emb[fq]))
        sV.append(float(palm_S[palm_index[pq], palm_index[pe]]))
        qF.append((face_q[fq] + face_q[fe]) / 2.0)
        qV.append((palm_q[pq] + palm_q[pe]) / 2.0)
    y = np.array([k[0] == k[2] for k in keys]).astype(np.int8)
    sF, sV, qF, qV = map(np.asarray, (sF, sV, qF, qV))
    if split == "subject":
        ha = P.half_a(dataset, seed)
        ina = np.array([k[0] in ha for k in keys])
        ena = np.array([k[2] in ha for k in keys])
        keep = (ina & ena) | (~ina & ~ena)
        keys = [k for k, m in zip(keys, keep) if m]
        sF, sV, qF, qV, y = sF[keep], sV[keep], qF[keep], qV[keep], y[keep]
        train = (ina & ena)[keep]
    elif split == "comparison":
        train = P.comparison_level_train_mask(len(keys))
    else:
        raise ValueError(split)
    zF, zV = zscore(sF, sF[train]), zscore(sV, sV[train])
    X2 = np.column_stack([zF, zV])
    X4 = np.column_stack([zF, zV, qF, qV])
    out = {"keys": keys, "labels": y.astype(bool), "test": ~train,
           "face_only": sF, "palm_only": sV, "sum": zF + zV,
           "logreg": logreg_scores(X2, y, train), "gbm": gbm_scores(X2, y, train), "gbm_q": gbm_scores(X4, y, train)}
    return out
