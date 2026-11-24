"""Face-quality measures (Fig. 2; face error-versus-discard table).

hand-crafted   geometric mean of a saturated Laplacian sharpness, a pose term from facial landmarks and an
               illumination-uniformity term
feature norm   norm of the un-normalised ArcFace embedding
eDifFIQA       Babnik et al., IEEE T-BIOM 2024: T (MobileFaceNet, ONNX release of the OpenCV Model Zoo) and
               S, M, L (iResNet-18/50/100 with an MLP head; authors' released weights, CC BY 4.0)
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

from .. import paths


# ----------------------------------------------------------------------------- hand-crafted
def sharpness(img_bgr: np.ndarray) -> float:
    lap = cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return float(np.clip(np.tanh(lap / 800.0), 0, 1))


def illumination(img_bgr: np.ndarray) -> float:
    L = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)[:, :, 0].astype(np.float64)
    mu = L.mean()
    return 0.0 if mu < 1e-6 else float(np.clip(1.0 - L.std() / (mu + 1.0), 0, 1))


def pose(landmarks) -> float:
    """exp(-(yaw^2 + pitch^2) / (2 * 15^2)) from five landmarks (eyes, nose, mouth corners)."""
    if landmarks is None:
        return 0.0
    lm = np.asarray(landmarks, np.float64).reshape(5, 2)
    eye_l, eye_r, nose = lm[0], lm[1], lm[2]
    mid = (eye_l + eye_r) / 2.0
    d = np.linalg.norm(eye_r - eye_l) + 1e-6
    yaw = np.degrees(np.arctan((nose[0] - mid[0]) / d * 2.0))
    pitch = np.degrees(np.arctan((nose[1] - mid[1] - 0.57 * d) / d * 2.0))   # 0.57: frontal ArcFace template
    return float(np.clip(np.exp(-(yaw ** 2 + pitch ** 2) / (2.0 * 15.0 ** 2)), 0, 1))


def handcrafted(img_bgr: np.ndarray, landmarks) -> float:
    s, p, i = sharpness(img_bgr), pose(landmarks), illumination(img_bgr)
    return float(np.cbrt(max(s, 1e-6) * max(p, 1e-6) * max(i, 1e-6)))


# ----------------------------------------------------------------------------- eDifFIQA
def ediffiqa_t(keys, image_dir=None, batch: int = 64) -> dict[str, float]:
    """eDifFIQA(T): BGR->RGB, 112x112, (x/255 - 0.5)/0.5, NCHW (as in the OpenCV Model Zoo wrapper)."""
    import onnxruntime as ort
    image_dir = image_dir or paths.XQLFW_DIR
    sess = ort.InferenceSession(str(paths.EDIFFIQA_T_ONNX), providers=["CPUExecutionProvider"])
    keys = sorted(keys)
    out = {}
    for i in range(0, len(keys), batch):
        b = keys[i:i + batch]
        x = np.stack([np.moveaxis((cv2.resize(cv2.cvtColor(cv2.imread(str(image_dir / k)), cv2.COLOR_BGR2RGB), (112, 112))
                                   / 255.0 - 0.5) / 0.5, -1, 0) for k in b]).astype(np.float32)
        out.update(dict(zip(b, map(float, sess.run(None, {"input": x})[0].ravel()))))
    return out


def ediffiqa_large(variant: str, keys, image_dir=None, batch: int = 64) -> dict[str, float]:
    """eDifFIQA(S|M|L) with the authors' code (EDIFFIQA_SRC) and weights; RGB, 112x112, Normalize(0.5, 0.5)."""
    import torch
    import torchvision.transforms as T
    from PIL import Image
    sys.path.insert(0, str(paths.EDIFFIQA_SRC))
    from model import iresnet                      # noqa: E402  (official eDifFIQA code)
    from model.mlp import MLP
    from model.ediffiqa import eDifFIQA
    image_dir = image_dir or paths.XQLFW_DIR
    backbone = {"S": iresnet.iresnet18, "M": iresnet.iresnet50, "L": iresnet.iresnet100}[variant]()
    m = eDifFIQA(backbone, MLP(in_dim=512, hidden_dim=1024, out_dim=1), return_feat=False)
    sd = torch.load(paths.EDIFFIQA_WEIGHTS[variant], map_location="cpu")
    sd = {k.replace("module.", ""): v for k, v in sd.get("state_dict", sd).items()}
    # a few BatchNorm buffers hold denormal floats (~1e-40) that slow CPU inference; zeroing them changes nothing
    sd = {k: (torch.where(v.abs() < 1e-30, torch.zeros_like(v), v) if v.is_floating_point() else v) for k, v in sd.items()}
    missing, _ = m.load_state_dict(sd, strict=False)
    assert not missing, "eDifFIQA weights do not match the architecture"
    m.eval()
    torch.set_flush_denormal(True)
    tr = T.Compose([T.Resize((112, 112)), T.ToTensor(), T.Normalize([.5] * 3, [.5] * 3)])
    keys = sorted(keys)
    out = {}
    with torch.no_grad():
        for i in range(0, len(keys), batch):
            b = keys[i:i + batch]
            x = torch.stack([tr(Image.open(image_dir / k).convert("RGB")) for k in b])
            out.update(dict(zip(b, map(float, m(x).squeeze(1)))))
    return out
