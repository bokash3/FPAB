"""Locations of the input data, the external models and the outputs.

Every location can be overridden with an environment variable, so the code never
depends on a particular machine:

    FPAB_DATA     raw datasets            (default: <repo>/data)
    FPAB_MODELS   external model weights  (default: <repo>/models)
    FPAB_OUT      all outputs             (default: <repo>/outputs)
    FPAB_PROTOCOL pools and pairings      (default: <repo>/protocol)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


DATA = _env("FPAB_DATA", REPO / "data")
MODELS = _env("FPAB_MODELS", REPO / "models")
OUT = _env("FPAB_OUT", REPO / "outputs")
PROTOCOL = _env("FPAB_PROTOCOL", REPO / "protocol")

# raw data (see docs/DATA.md for how to obtain each dataset)
LFW_DIR = DATA / "lfw"                      # original LFW images: <Subject>/<Subject>_NNNN.jpg
XQLFW_DIR = DATA / "xqlfw"                  # XQLFW aligned 112x112 images, same file names as LFW
CASIA_DIR = DATA / "casia_ms"               # CASIA-MS: *_850_*.jpg (768x576)
VERA_DIR = DATA / "vera"                    # VERA PalmVein raw: <subject>/<...>/<subj>_<hand>_<session>_<n>.png

# external models
ARCFACE_ONNX = MODELS / "buffalo_l" / "w600k_r50.onnx"
SCRFD_ONNX = MODELS / "buffalo_l" / "det_10g.onnx"
EDIFFIQA_T_ONNX = MODELS / "ediffiqa" / "ediffiqa_tiny_jun2024.onnx"
EDIFFIQA_WEIGHTS = {v: MODELS / "ediffiqa" / f"eDifFIQA_{v}" / "pytorch_model.bin" for v in "SML"}
EDIFFIQA_SRC = _env("EDIFFIQA_SRC", MODELS / "ediffiqa" / "src")      # clone of github.com/LSIbabnikz/eDifFIQA
UNIROT_DIR = _env("UNIROT_DIR", MODELS / "UniRot-ROI")                # UniRot-ROI code and weights (optional)

DATASETS = ("casia", "vera")


def out(*parts: str) -> Path:
    """Path inside the output directory; parent folders are created."""
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
