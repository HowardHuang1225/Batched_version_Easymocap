"""E36 check for THuman cases only (never an input to the fit): our SMPL-X vs the neutral refit of THuman's own fit of the scan.

  pose   PA-MPJPE of SMPL-X's 22 body joints (pelvis .. wrists), both posed with their own betas, root rotation removed by the
         similarity alignment (rotation, translation, scale); cm at the reference's size
  shape  PVE-T-SC: all poses zero (T-pose), vertices centred, ours scaled onto the reference (least squares), mean vertex distance
         in mm at the reference's size; i.e. body proportions and girth, not overall size (one photo cannot give the size).
         "mean body" = the same with betas 0, the shape you get without any shape fitting.
         signed = mean of the aligned difference along the reference's vertex normals over the torso + upper legs + upper arms
         (vertices with |x| < 0.45 m in T-pose, i.e. not hands): + = ours wider, - = ours slimmer (mm)
Reference: shape_ref/nfit/<sid>.npz (thuman_nfit.py; env E36_NFIT = another folder). Model: EasyMocap's SMPLXModel on SMPLX_NEUTRAL.pkl (same file as IDOL).
Usage: python thuman_check.py <sid> <fit json> [<fit json> ...]   (env EMC_ROOT = EasyMocap copy)   -> JSON per fit
"""
import json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "easymocap_cfg")]           # local layout, or all scripts in one folder (the 3060)
from e36_common import load_model, load_params  # noqa: E402

REF = Path(os.environ.get("E36_NFIT", HERE / "nfit"))


def run(model, poses, shapes):
    p = dict(poses=torch.tensor(poses, dtype=torch.float32).reshape(1, -1), shapes=torch.tensor(shapes, dtype=torch.float32).reshape(1, -1),
             expression=torch.zeros(1, 10), Rh=torch.zeros(1, 3), Th=torch.zeros(1, 3))
    with torch.no_grad(): V = model(p, return_verts=True, return_tensor=True)[0].cpu().numpy().astype(np.float64)
    J = model.J_regressor.cpu().numpy() @ V if model.J_regressor.shape[1] == V.shape[0] else None
    return V, J


def procrustes(X, Y):
    mx, my = X.mean(0), Y.mean(0); X0, Y0 = X - mx, Y - my
    U, S, Vt = np.linalg.svd(X0.T @ Y0); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (X0 ** 2).sum()
    return s * X0 @ R + my


def normals(V, F):
    n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3): np.add.at(n, F[:, k], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def pve_t_sc(Vo, Vr, F=None):
    Xo, Xr = Vo - Vo.mean(0), Vr - Vr.mean(0); s = (Xo * Xr).sum() / (Xo ** 2).sum(); d = s * Xo - Xr
    if F is None: return float(np.linalg.norm(d, axis=1).mean() * 1000)
    sel = np.abs(Xr[:, 0]) < 0.45
    return float(np.linalg.norm(d, axis=1).mean() * 1000), float(((d * normals(Xr, F)).sum(1))[sel].mean() * 1000)


def main():
    sid = sys.argv[1]; r = np.load(REF / f"{sid}.npz"); model = load_model("cpu"); F = np.asarray(model.faces, np.int64)
    pr = np.zeros(165); pr[3:66] = r["body_pose"]; br = r["betas"][:10]
    Vr, Jr = run(model, pr, br); Vr0, _ = run(model, np.zeros(165), br)
    Vm0, _ = run(model, np.zeros(165), np.zeros(10))
    mb = pve_t_sc(Vm0, Vr0, F); out = dict(sid=sid, mean_body_pve_t_sc_mm=mb[0], mean_body_signed_mm=mb[1], fits={})
    for f in sys.argv[2:]:
        p = load_params(f); po = p["poses"].ravel().copy(); po[:3] = 0; po[66:] = 0
        Vo, Jo = run(model, po, p["shapes"].ravel()); Vo0, _ = run(model, np.zeros(165), p["shapes"].ravel())
        d = np.linalg.norm(procrustes(Jo[:22], Jr[:22]) - Jr[:22], axis=1) * 100
        e = pve_t_sc(Vo0, Vr0, F); out["fits"][f] = dict(pa_mpjpe_cm=float(d.mean()), pve_t_sc_mm=e[0], signed_mm=e[1])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
