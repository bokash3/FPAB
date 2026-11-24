"""Calibration data for the per-trait models, and the Pool-B comparisons of a pairing.

Face   all genuine XQLFW comparisons among the LFW identities that the pairing does not use (about 15,000) and
       60,000 random impostor draws among the same images (pairs of the same identity are discarded). The draws
       come from one NumPy generator (seed 0) consumed pairing by pairing.
Palm   Pool-A hands of a dataset: CASIA images 1-3 (gallery) against 4-6 (probe); VERA session 1 against
       session 2 (1,260 genuine and 175,140 impostor comparisons for CASIA, 3,850 and 589,050 for VERA).
"""
from __future__ import annotations

import numpy as np

from .. import protocol as P

N_FACE_IMPOSTOR_DRAWS = 60_000


class FaceData:
    """Unit ArcFace embeddings and per-image face quality, grouped by LFW identity."""

    def __init__(self, emb: dict[str, np.ndarray], quality: dict[str, float] | None = None):
        self.emb = emb
        self.quality = quality or {}
        self.by_identity: dict[str, list[str]] = {}
        for k in emb:                                  # keys are sorted, so identities and images are sorted
            self.by_identity.setdefault(P.face_identity(k), []).append(k)

    def score(self, a: str, b: str) -> float:
        return float(self.emb[a] @ self.emb[b])


def face_calibration_pairs(fd: FaceData, used_identities: set[str], rng: np.random.Generator):
    """Genuine and impostor calibration pairs for one pairing; returns (pairs, labels)."""
    cal = [k for ident, ks in fd.by_identity.items() if ident not in used_identities for k in ks]
    idents = np.array(sorted({P.face_identity(k) for k in cal}))
    gen = [(a, b) for ident in idents for i, a in enumerate(fd.by_identity[ident]) for b in fd.by_identity[ident][i + 1:]]
    ia = rng.integers(0, len(cal), N_FACE_IMPOSTOR_DRAWS)
    ib = rng.integers(0, len(cal), N_FACE_IMPOSTOR_DRAWS)
    imp = [(cal[a], cal[b]) for a, b in zip(ia, ib) if P.face_identity(cal[a]) != P.face_identity(cal[b])]
    return gen + imp, np.r_[np.ones(len(gen)), np.zeros(len(imp))]


def pool_a_gallery_probe(dataset: str, sample_ids: list[str]):
    """Gallery and probe samples of the Pool-A calibration comparisons, in the order of `sample_ids`."""
    if dataset == "casia":
        gal = [s for s in sample_ids if int(s[-2:]) <= 3]
        prb = [s for s in sample_ids if int(s[-2:]) >= 4]
    else:
        gal = [s for s in sample_ids if "_s1_" in s]
        prb = [s for s in sample_ids if "_s2_" in s]
    return gal, prb


def palm_calibration(dataset: str, sample_ids, S_probe_gallery, quality: dict[str, float] | None = None):
    """Flattened Pool-A calibration comparisons: (scores, comparison quality or None, labels)."""
    gal, prb = pool_a_gallery_probe(dataset, list(sample_ids))
    y = np.array([[P.hand_of(p) == P.hand_of(g) for g in gal] for p in prb]).ravel().astype(int)
    q = None
    if quality is not None:
        q = np.array([[min(quality[p], quality[g]) for g in gal] for p in prb]).ravel()
    return np.asarray(S_probe_gallery).ravel(), q, y


def pool_b_comparisons(dataset: str, seed: int, fd: FaceData, palm_scores: np.ndarray, palm_index: dict[str, int],
                       palm_quality: dict[str, float] | None = None, palm_pair_quality=None):
    """Face and palm scores and comparison qualities of all Pool-B comparisons of a pairing (canonical order).

    palm_pair_quality: optional (matrix, index) giving a comparison-level palm quality instead of min(q(p), q(g)).
    """
    F = P.face_records(dataset, seed)
    R = P.palm_records(dataset)
    vs = P.subjects(dataset, seed)
    rows = []
    for i in vs:
        for t in range(P.N_TEST):
            fq, pq = F[i]["test"][t], R[i]["test"][t]
            for j in vs:
                for e in range(P.N_ENROL):
                    fe, pe = F[j]["enrollment"][e], R[j]["enrollment"][e]
                    if palm_pair_quality is not None:
                        M, idx = palm_pair_quality
                        qv = M[idx[pq], idx[pe]]
                    else:
                        qv = min(palm_quality[pq], palm_quality[pe]) if palm_quality else np.nan
                    rows.append((fd.score(fq, fe), min(fd.quality[fq], fd.quality[fe]) if fd.quality else np.nan,
                                 palm_scores[palm_index[pq], palm_index[pe]], qv, i == j))
    sF, qF, sV, qV, lab = np.array(rows, dtype=float).T
    return {"sF": sF, "qF": qF, "sV": sV, "qV": qV, "lab": lab.astype(bool)}


def face_qualities_of_comparisons(dataset: str, seed: int, quality: dict[str, float]):
    """(probe quality, enrolment quality) of every Pool-B comparison of a pairing (canonical order)."""
    F = P.face_records(dataset, seed)
    vs = P.subjects(dataset, seed)
    qp, qg = [], []
    for i in vs:
        for t in range(P.N_TEST):
            for j in vs:
                for e in range(P.N_ENROL):
                    qp.append(quality[F[i]["test"][t]])
                    qg.append(quality[F[j]["enrollment"][e]])
    return np.array(qp), np.array(qg)
