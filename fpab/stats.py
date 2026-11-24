"""Cluster bootstrap over palm-vein persons (primary) and over persons and face identities (sensitivity).

All 20 pairings reuse the same palm-vein hands, so they are not independent replications. In each resample the
persons are drawn with replacement; a genuine comparison of a hand of person i gets weight k_i and an impostor
comparison between persons i and j gets k_i * k_j, where k is the number of times a person was drawn (the two
hands of a person are resampled together). The two-way bootstrap also resamples face identities independently
and multiplies the weights. Every metric is recomputed on the weighted comparisons.

Reported per contrast: observed difference, percentile 95% CI and a two-sided p-value (twice the smaller of the
shares of resampled differences >= 0 and <= 0).
"""
from __future__ import annotations

import numpy as np

from .metrics import weighted

B_DEFAULT = 10_000


def summary(observed: float, draws) -> dict:
    d = np.asarray(draws)
    return {"delta": round(float(observed), 6),
            "ci": [round(float(np.percentile(d, 2.5)), 6), round(float(np.percentile(d, 97.5)), 6)],
            "p2": round(float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))), 5)}


def multiplicities(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def comparison_weights(labels, probe, enrol, m):
    return np.where(labels, m[probe], m[probe] * m[enrol])


class PooledBootstrap:
    """Contrasts of metrics computed once over the pooled comparisons of all pairings."""

    def __init__(self, labels, probe_person, enrol_person, probe_face=None, enrol_face=None):
        self.lab = labels.astype(bool)
        self.PP, self.PE, self.FP, self.FE = probe_person, enrol_person, probe_face, enrol_face
        self.n_p = int(max(probe_person.max(), enrol_person.max()) + 1)
        self.n_f = None if probe_face is None else int(max(probe_face.max(), enrol_face.max()) + 1)

    def run(self, scores: dict[str, np.ndarray], contrasts, B: int = B_DEFAULT, two_way: bool = False):
        order = {k: np.argsort(-v, kind="mergesort") for k, v in scores.items()}
        need = sorted({x for c in contrasts for x in c})
        base = {k: weighted(order[k], self.lab, np.ones(len(self.lab))) for k in need}
        rng = np.random.default_rng(0)
        D = {c: [] for c in contrasts}
        for _ in range(B):
            w = comparison_weights(self.lab, self.PP, self.PE, multiplicities(rng, self.n_p))
            if two_way:
                w = w * comparison_weights(self.lab, self.FP, self.FE, multiplicities(rng, self.n_f))
            e = {k: weighted(order[k], self.lab, w) for k in need}
            for a, b in contrasts:
                D[(a, b)].append(e[a] - e[b])
        return base, {f"{a}-{b}": {m: summary(base[a][i] - base[b][i], np.array(D[(a, b)])[:, i])
                                   for i, m in enumerate(["EER", "FNMR"])} for a, b in contrasts}


class PerPairingBootstrap:
    """Contrasts of metrics computed per pairing (own threshold) and averaged over the pairings."""

    def __init__(self, per: list[dict], n_persons: int, n_faces: int | None = None):
        """per: one dict per pairing with y, P, E (person indices) and optionally FP, FE (face indices)."""
        self.per, self.n_p, self.n_f = per, n_persons, n_faces

    def stat(self, names, mp, mf=None):
        out = {n: [] for n in names}
        for d in self.per:
            w = comparison_weights(d["y"], d["P"], d["E"], mp)
            if mf is not None:
                w = w * comparison_weights(d["y"], d["FP"], d["FE"], mf)
            for n in names:
                out[n].append(weighted(d["order"][n], d["y"], w))
        return {n: np.mean(v, 0) for n, v in out.items()}

    def run(self, names, contrasts, B: int = B_DEFAULT, two_way=()):
        for d in self.per:
            d["order"] = {n: np.argsort(-d["scores"][n], kind="mergesort") for n in names}
        base = self.stat(names, np.ones(self.n_p))
        rng, rng2 = np.random.default_rng(0), np.random.default_rng(1)
        D = {c: [] for c in contrasts}
        D2 = {c: [] for c in two_way}
        need2 = sorted({x for c in two_way for x in c})
        for _ in range(B):
            e = self.stat(names, multiplicities(rng, self.n_p))
            for a, b in contrasts:
                D[(a, b)].append(e[a] - e[b])
            if two_way:
                mp2 = multiplicities(rng2, self.n_p)
                mf = multiplicities(rng2, self.n_f)
                e2 = self.stat(need2, mp2, mf)
                for a, b in two_way:
                    D2[(a, b)].append(e2[a] - e2[b])
        res = {"base": {n: [round(float(x), 6) for x in v] for n, v in base.items()},
               "contrasts": {f"{a}-{b}": {m: summary(base[a][i] - base[b][i], np.array(D[(a, b)])[:, i])
                                          for i, m in enumerate(["EER", "FNMR"])} for a, b in contrasts}}
        if two_way:
            res["two_way"] = {f"{a}-{b}": {m: summary(base[a][i] - base[b][i], np.array(D2[(a, b)])[:, i])
                                           for i, m in enumerate(["EER", "FNMR"])} for a, b in two_way}
        return res


def holm(pvalues) -> list[float]:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj.tolist()
