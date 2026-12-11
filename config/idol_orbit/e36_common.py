"""E36 shared helpers: cameras, SMPL-X model, keypoint index maps, fit files.

Works inside the easymocap container (EasyMocap at /workspace/EasyMocap) and anywhere else that has a copy of EasyMocap's
easymocap/bodymodel + data/smplx (set EMC_ROOT).
"""
import json, os, re, sys
from os.path import join

import cv2
import numpy as np
import torch

EMC_ROOT = os.environ.get("EMC_ROOT", "/workspace/EasyMocap")
sys.path.insert(0, EMC_ROOT)
from easymocap.bodymodel.smplx import SMPLXModel  # noqa: E402

# model keypoints (EasyMocap SMPL-X regressor: body25 0-24, hands 25-66, face 67-117) <-> ViTPose whole-body 133 (triangulated)
BODY_EST = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11, 19, 20, 21, 22, 23, 24]
BODY_GT = list(range(23))
HAND_EST = [7] + list(range(26, 46)) + list(range(46, 67))
HAND_GT = list(range(91, 133))
FACE_EST = list(range(67, 118))
FACE_GT = list(range(40, 91))
PARAM_KEYS = ("poses", "shapes", "expression", "Rh", "Th")


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = SMPLXModel(model_path=join(EMC_ROOT, "data/smplx/smplx/SMPLX_NEUTRAL.pkl"),
                   regressor_path=join(EMC_ROOT, "data/smplx/J_regressor_body25_smplx.txt"),
                   num_pca_comps=45, use_pca=False, NUM_SHAPES=10, num_expression_coeffs=10, device=device)
    return m.to(device)   # SMPLXModel registers its hand buffers after the parent's .to(device), so they would stay on the CPU


def _read_yml(path):
    """EasyMocap / OpenCV camera yml -> (names, {key: array}). Parsed as text: the 3060's OpenCV 4.11 FileStorage returned
    overwritten numbers for some files (df03: values up to 6e18 off)."""
    txt = open(path).read()
    names = re.findall(r'^\s*-\s*"?([^"\n]+?)"?\s*$', txt.split("names:")[1].split("!!opencv-matrix")[0], re.M) if "names:" in txt else []
    mats = {}
    for m in re.finditer(r"^(\w+):\s*!!opencv-matrix\s*rows:\s*(\d+)\s*cols:\s*(\d+)\s*dt:\s*\w+\s*data:\s*\[([^\]]*)\]", txt, re.M):
        mats[m.group(1)] = np.array([float(v) for v in m.group(4).replace("\n", " ").split(",") if v.strip()], np.float64).reshape(int(m.group(2)), int(m.group(3)))
    return names, mats


def read_cams(root):
    """EasyMocap intri.yml / extri.yml -> {name: dict(K, R, T)} (world -> camera, OpenCV)."""
    names, I = _read_yml(join(root, "intri.yml")); _, E = _read_yml(join(root, "extri.yml"))
    cams = {}
    for n in names:
        R = E[f"Rot_{n}"] if f"Rot_{n}" in E else cv2.Rodrigues(E[f"R_{n}"])[0]
        K = I[f"K_{n}"]; K = np.array([[K[0, 0], 0, K[0, 2]], [0, K[1, 1], K[1, 2]], [0, 0, 1]], np.float64)
        cams[n] = dict(K=K, R=R, T=E[f"T_{n}"].reshape(3, 1))
    return cams


def load_params(path):
    p = json.load(open(path))[0]
    return {k: np.array(p[k], np.float64).reshape(1, -1) for k in PARAM_KEYS}


def save_params(path, params, extra=None):
    """Same layout as EasyMocap's smplx/000000.json, full float precision."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = dict(id=0, **{k: np.asarray(params[k], np.float64).reshape(1, -1).tolist() for k in PARAM_KEYS})
    if extra: d.update(extra)
    json.dump([d], open(path, "w"), indent=1)


def to_torch(params, device):
    return {k: torch.tensor(np.asarray(v, np.float32).reshape(1, -1), device=device) for k, v in params.items()}


def load_k3d(out):
    """Triangulated ViTPose whole-body keypoints (133 x 4: x, y, z, confidence), metres."""
    return np.array(json.load(open(join(out, "keypoints3d_raw", "000000.png.json")))[0]["keypoints3d"], np.float64)
