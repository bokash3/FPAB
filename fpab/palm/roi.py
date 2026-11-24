"""Palm region of interest (ROI).

ROIs are localised with the UniRot-ROI pipeline (Almaktari, Bokash and Humbe, 2026), which segments the hand,
estimates its in-plane rotation and regresses a square ROI. This module contains the geometry needed to cut the
128x128 crops from the localised squares, and a thin wrapper that runs UniRot-ROI when its code and weights are
available (set UNIROT_DIR). The squares produced for this study are distributed with the derived data, so the
crops can be regenerated from the raw images without running the localisation network.

CASIA-MS images are used as captured (768x576). VERA images are rotated by 90 degrees and letterboxed into the
same 768x576 frame before localisation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

from .. import paths

FRAME_W, FRAME_H = 768, 576
CROP = 128


def vera_frame_matrix(w_up: int, h_up: int) -> np.ndarray:
    """2x3 affine map of an upright VERA image (w_up x h_up) into the 768x576 frame (rotated 90 deg, letterboxed)."""
    R = np.array([[0, 1, 0], [-1, 0, w_up - 1], [0, 0, 1]], np.float64)
    wr, hr = h_up, w_up
    s = min(FRAME_W / wr, FRAME_H / hr)
    ox, oy = (FRAME_W - wr * s) / 2.0, (FRAME_H - hr * s) / 2.0
    S = np.array([[s, 0, ox], [0, s, oy], [0, 0, 1]], np.float64)
    return (S @ R)[:2]


def load_frame(path: str, dataset: str) -> np.ndarray:
    """Grey image in the common 768x576 frame."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if dataset == "vera":
        h, w = g.shape
        g = cv2.warpAffine(g, vera_frame_matrix(w, h), (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return g


def square_corners(cx: float, cy: float, side: float, theta_deg: float) -> np.ndarray:
    """Corners (TL, TR, BR, BL) of a square rotated by theta (OpenCV sign convention)."""
    h = side / 2.0
    base = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], np.float64)
    a = math.radians(theta_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, s], [-s, c]])
    return base @ R.T + np.array([cx, cy])


def oriented_crop(img: np.ndarray, cx: float, cy: float, side: float, theta: float, out: int = CROP) -> np.ndarray:
    """Upright out x out crop of a rotated square (bilinear interpolation)."""
    c = square_corners(cx, cy, side, theta).astype(np.float32)
    dst = np.float32([[0, 0], [out - 1, 0], [out - 1, out - 1]])
    M = cv2.getAffineTransform(c[:3], dst)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_from_square(path: str, dataset: str, square) -> np.ndarray:
    """ROI crop of one raw image from its square (cx, cy, side, theta) in the 768x576 frame."""
    return oriented_crop(load_frame(path, dataset), *square)


class UniRotROI:
    """Runs the three UniRot-ROI stages (hand mask, rotation, square) on one image in the 768x576 frame.

    Requires the UniRot-ROI repository (code in <UNIROT_DIR>/experiments and <UNIROT_DIR>/pipeline_models,
    weights in <UNIROT_DIR>/models/unirot_roi/stage{1,2,3}_seed<seed>.pt).
    """

    def __init__(self, seed: int = 42, root: Path | None = None, device: str = "cpu"):
        import torch
        from argparse import Namespace
        root = Path(root or paths.UNIROT_DIR)
        sys.path.insert(0, str(root / "experiments"))
        import full_pipeline_eval as fp          # noqa: E402  (UniRot-ROI)
        self.fp, self.dev = fp, torch.device(device)
        w = root / "models" / "unirot_roi"
        ns = Namespace(pipeline_dir=str(root / "pipeline_models"), random_weights=False,
                       seg_ckpt_pattern=str(w / "stage1_seed{seed}.pt"), rot_ckpt_pattern=str(w / "stage2_seed{seed}.pt"),
                       roi_ckpt_pattern=str(w / "stage3_seed{seed}.pt"))
        (self.seg, self.rot, self.roi), self.RotCls = fp.build_models(ns, seed, self.dev)

    def square(self, frame: np.ndarray) -> list[float]:
        fp = self.fp
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        m = fp.stage1_mask(self.seg, rgb, self.dev)
        ang = fp.stage2_angle(self.rot, self.RotCls, m, self.dev)
        sq = fp.to_raw(fp.stage3_square(self.roi, fp.rotate_mask(m, ang), self.dev), ang, FRAME_W, FRAME_H)
        return [float(x) for x in sq]


def dark_fraction(crops: np.ndarray, dark: int = 30) -> np.ndarray:
    """Share of ROI pixels darker than `dark` grey levels (background outside the palm)."""
    X = crops.reshape(len(crops), -1)
    return (X < dark).mean(1)


ROI_FAILURE_DARK = 30
ROI_FAILURE_SHARE = 0.10


def roi_failures(crops: np.ndarray) -> np.ndarray:
    """Operational ROI-failure rule: more than 10% of the ROI pixels darker than 30 grey levels."""
    return dark_fraction(crops, ROI_FAILURE_DARK) > ROI_FAILURE_SHARE
