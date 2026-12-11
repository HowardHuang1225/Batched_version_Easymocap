"""Pose priors for the SMPL-X fitting stages (config/mvmp/meta_fit_SMPLX_face.yml, meta_fit_SMPLX.yml, config/idol_orbit/).

Why: in this fork the SMPL-X `poses` hold 165 values with the root at 0:3 (SMPLXModel.stitch_pose). The configs used
easymocap.multistage.gmm.GMMPrior with start 0 / end 69, but that GMM (CMU, gmm_08.pkl) is over SMPL's 69 body-pose values without the
root (joints 1-23; EasyMocap's own default is start 3 / end 72). So every body joint was scored with its neighbour's distribution,
and SMPL-X's jaw (poses[66:69]) with SMPL's right hand, whose mean is a sideways roll: fitted jaws rolled 7-33 deg (skewed chin and
lips). Also the jaw was nearly free in fit_face (regPose 0.05 on all 3 axes) and the fingers had no anatomical prior (they stayed at
the mean hand). Found and tested on one-frame multi-view orbit videos (E36, config/idol_orbit/README.md).

  GMMPriorBody  the same CMU GMM, restricted to the 21 body joints and aligned: poses[3:66] (SMPL-X joints 1-21) vs the GMM's first
                63 values (SMPL joints 1-21, the same joints), using each Gaussian's marginal over those 63 values. Same merged
                min-over-components negative log-likelihood as easymocap.multistage.gmm.MaxMixturePrior.
  HandPrior     Gaussian prior on the fingers from SMPL-X's own hand PCA (hands_componentsl / r: rows orthogonal, scaled by each
                component's spread). poses[75:120] / [120:165] are the pose relative to the mean hand (the model adds hands_mean);
                pose @ inverse(components) = unit-variance coefficients; loss = sum of their squares, both hands.
  JawPrior      jaw (poses[66:69]): opening (x > 0) loose, closing past rest (x < 0) and sideways (y, z) firm:
                (w_open max(x, 0))^2 + (w_side min(x, 0))^2 + (w_side y)^2 + (w_side z)^2.
Interface as the losses in loss.py: loss(output, infos) -> scalar, output = {'poses': (..., 165)}. Relative paths are resolved from
the repository root (or EMC_ROOT if set).
"""
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get("EMC_ROOT", Path(__file__).resolve().parents[2]))


def _path(p):
    return p if os.path.isabs(p) else str(ROOT / p)


def _poses(pred):
    p = pred["poses"]
    return p.reshape(-1, p.shape[-1])


class GMMPriorBody(nn.Module):
    def __init__(self, gmm_path="easymocap/multistage/gmm_08.pkl", start=3, ndim=63):
        super().__init__()
        g = pickle.loads(open(_path(gmm_path), "rb").read().replace(b"\r\n", b"\n"), encoding="latin1")
        means = g["means"][:, :ndim].astype(np.float64); covs = g["covars"][:, :ndim, :ndim].astype(np.float64)
        sq = np.array([np.sqrt(np.linalg.det(c)) for c in covs])
        nll = -np.log(g["weights"] / ((2 * np.pi) ** (ndim / 2.) * (sq / sq.min())))
        self.start, self.ndim = start, ndim
        self.register_buffer("means", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("precisions", torch.tensor(np.stack([np.linalg.inv(c) for c in covs]), dtype=torch.float32))
        self.register_buffer("nll_weights", torch.tensor(nll, dtype=torch.float32))

    def forward(self, pred, target=None):
        d = _poses(pred)[:, self.start:self.start + self.ndim][:, None] - self.means[None]
        q = torch.einsum("bmi,mij,bmj->bm", d, self.precisions, d)
        return (0.5 * q + self.nll_weights[None]).min(dim=1)[0].mean()


class HandPrior(nn.Module):
    def __init__(self, model_path="data/smplx/smplx/SMPLX_NEUTRAL.pkl"):
        super().__init__()
        d = pickle.load(open(_path(model_path), "rb"), encoding="latin1")
        for side in ("l", "r"):
            C = np.asarray(d[f"hands_components{side}"], np.float64)
            self.register_buffer(f"inv_{side}", torch.tensor(np.linalg.inv(C), dtype=torch.float32))

    def coefficients(self, poses):
        return poses[:, 75:120] @ self.inv_l, poses[:, 120:165] @ self.inv_r

    def forward(self, pred, target=None):
        cl, cr = self.coefficients(_poses(pred))
        return ((cl ** 2).sum(1) + (cr ** 2).sum(1)).mean()


class JawPrior(nn.Module):
    def __init__(self, w_open=1.0, w_side=10.0):
        super().__init__()
        self.w_open, self.w_side = w_open, w_side

    def forward(self, pred, target=None):
        j = _poses(pred)[:, 66:69]; x = j[:, 0]
        return ((self.w_open * x.clamp(min=0)) ** 2 + (self.w_side * x.clamp(max=0)) ** 2
                + (self.w_side * j[:, 1]) ** 2 + (self.w_side * j[:, 2]) ** 2).mean()
