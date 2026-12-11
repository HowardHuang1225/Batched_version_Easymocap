"""E36: world units -> metres for one video, from its first triangulation (run inside the easymocap container).

scale = median over 12 limbs of (SMPL-X neutral mean-shape limb length / triangulated limb length). Limbs = the lab's fitShape pairs
(config/mvmp/meta_fit_SMPLX*.yml: SMPL-X body25 output vs ViTPose whole-body index), so after scaling, the person has mean-shape limbs
and fitShape only has to explain proportions. Absolute height is not recoverable from one photo; this picks an average-sized adult.

Usage: python est_scale.py <keypoints3d_raw/000000.json> [--min-conf 0.3]   -> prints JSON {scale, limbs, ...}
"""
import argparse, json, sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/EasyMocap")
EST = [[2, 5], [2, 3], [5, 6], [3, 4], [6, 7], [5, 12], [2, 9], [9, 12], [9, 10], [10, 11], [12, 13], [13, 14]]
GT = [[6, 5], [6, 8], [5, 7], [8, 10], [7, 9], [5, 11], [6, 12], [12, 11], [12, 14], [14, 16], [11, 13], [13, 15]]
NAMES = ["shoulders", "R upper arm", "L upper arm", "R forearm", "L forearm", "L torso", "R torso", "hips", "R thigh", "R shin",
         "L thigh", "L shin"]


def model_limbs():
    from easymocap.bodymodel.smplx import SMPLXModel  # as myeasymocap.io.model.SMPLXLoader builds it (no hand PCA)
    model = SMPLXModel(model_path="data/smplx/smplx/SMPLX_NEUTRAL.pkl", regressor_path="data/smplx/J_regressor_body25_smplx.txt",
                       num_pca_comps=45, use_pca=False, NUM_SHAPES=10, num_expression_coeffs=10)
    dev = getattr(model, "device", "cpu")
    params = {k: torch.zeros(1, n, device=dev) for k, n in dict(poses=165, shapes=10, expression=10, Rh=3, Th=3).items()}
    with torch.no_grad():
        k = model.keypoints(params, return_tensor=True)
    k = k[0].detach().cpu().numpy()[:, :3]
    return np.array([np.linalg.norm(k[a] - k[b]) for a, b in EST])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("k3d"); ap.add_argument("--min-conf", type=float, default=0.3)
    a = ap.parse_args()
    d = json.load(open(a.k3d))
    people = d if isinstance(d, list) else d.get("annots", d)
    if isinstance(people, dict): people = [people]
    p = people[0]
    k = np.array(p["keypoints3d"], np.float64)
    ml = model_limbs(); rows = []; ratios = []
    for (i, j), n, m in zip(GT, NAMES, ml):
        c = min(k[i, 3], k[j, 3]) if k.shape[1] > 3 else 1.0
        L = float(np.linalg.norm(k[i, :3] - k[j, :3]))
        ok = c >= a.min_conf and L > 0
        rows.append(dict(limb=n, model_m=round(float(m), 4), tri=round(L, 4), conf=round(float(c), 3), ratio=round(float(m / L), 4) if L else None,
                         used=bool(ok)))
        if ok: ratios.append(m / L)
    r = np.array(ratios)
    print(json.dumps(dict(scale=float(np.median(r)), n_limbs=len(r), ratio_iqr_rel=float((np.percentile(r, 75) - np.percentile(r, 25)) / np.median(r)),
                          n_people=len(people), limbs=rows), indent=1))


if __name__ == "__main__":
    main()
