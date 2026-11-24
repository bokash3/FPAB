"""ArcFace face embeddings and the facial landmarks used by the hand-crafted pose term.

Matcher: the public ArcFace ResNet-50 trained on WebFace600K (InsightFace buffalo_l release, w600k_r50.onnx),
weights frozen, run with ONNX Runtime on CPU. Input: the aligned 112x112 XQLFW image (BGR file -> RGB,
(x - 127.5) / 127.5, done by InsightFace). The face score is the cosine similarity of the L2-normalised
512-dimensional embeddings, in [-1, 1].
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import paths


def arcface():
    from insightface.model_zoo import get_model
    rec = get_model(str(paths.ARCFACE_ONNX), providers=["CPUExecutionProvider"])
    rec.prepare(ctx_id=-1)
    return rec


def embed(keys, image_dir=None):
    """face key -> (unit embedding float32, feature norm) for XQLFW images."""
    image_dir = image_dir or paths.XQLFW_DIR
    rec = arcface()
    out = {}
    for k in keys:
        f = rec.get_feat(cv2.imread(str(image_dir / k))).ravel()
        n = float(np.linalg.norm(f))
        out[k] = ((f / n).astype(np.float32), n)
    return out


def centre_face_landmarks(keys, image_dir=None) -> dict[str, list]:
    """Five SCRFD landmarks of the detected face nearest the image centre in the original LFW image.

    LFW images can contain several faces; the subject is the one nearest the centre. The landmarks are used
    only by the pose term of the hand-crafted face quality.
    """
    from insightface.model_zoo import get_model
    image_dir = image_dir or paths.LFW_DIR
    det = get_model(str(paths.SCRFD_ONNX), providers=["CPUExecutionProvider"])
    det.prepare(ctx_id=-1, input_size=(256, 256), det_thresh=0.3)
    out = {}
    for k in keys:
        img = cv2.imread(str(image_dir / k))
        b, kps = det.detect(img, max_num=0)
        if len(b) == 0:
            continue
        c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
        j = int(np.argmin(np.hypot(c[:, 0] - img.shape[1] / 2, c[:, 1] - img.shape[0] / 2)))
        out[k] = kps[j].tolist()
    return out
