"""Small helpers to read and write the intermediate results in the output directory."""
from __future__ import annotations

import json
import pickle

import numpy as np

from . import paths


def save_json(obj, *parts):
    p = paths.out(*parts)
    json.dump(obj, open(p, "w"), indent=1)
    return p


def load_json(*parts):
    return json.load(open(paths.OUT.joinpath(*parts)))


def save_pickle(obj, *parts):
    p = paths.out(*parts)
    pickle.dump(obj, open(p, "wb"))
    return p


def load_pickle(*parts):
    return pickle.load(open(paths.OUT.joinpath(*parts), "rb"))


def save_npz(*parts, **arrays):
    p = paths.out(*parts)
    np.savez_compressed(p, **arrays)
    return p


def load_npz(*parts):
    return np.load(paths.OUT.joinpath(*parts), allow_pickle=False)


def crops(dataset: str) -> dict[str, np.ndarray]:
    """sample id -> 128x128 ROI crop (all Pool-A and Pool-B samples of a dataset)."""
    z = load_npz("rois", f"{dataset}.npz")
    return dict(zip(z["sids"].tolist(), z["crops"]))


def veins(dataset: str) -> dict[str, np.ndarray]:
    z = load_npz("palm", f"{dataset}_veins.npz")
    return dict(zip(z["sids"].tolist(), z["veins"]))


def face_data(measure: str | None = None):
    """FaceData with the unit embeddings and (optionally) one face-quality measure."""
    from .fusion.calibration import FaceData
    z = load_npz("face", "embeddings.npz")
    emb = dict(zip(z["keys"].tolist(), z["emb"]))
    q = load_json("face", "quality.json")[measure] if measure else None
    return FaceData(emb, q)


def palm_scores(dataset: str):
    """Pool-B Miura scores (all samples x all samples), the index of the samples and the peak-sharpness surface."""
    z = load_npz("palm", f"{dataset}_poolB_scores.npz")
    sids = z["sids"].tolist()
    return z["S"], {s: i for i, s in enumerate(sids)}, z["z"]
