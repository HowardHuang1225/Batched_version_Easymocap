"""E36: check one EasyMocap SMPL-X fit of a HumanOrbit video (run inside the easymocap container).

Per view (every kept frame = one camera): the fitted SMPL-X mesh is projected with that view's camera, its silhouette filled
(union of the projected triangles, each filled on its own), and compared with the frame's person mask (E21's BiRefNet mask, copied by prep_emc.py):
  inside = |SMPL-X silhouette AND mask| / |SMPL-X silhouette|   (the body should lie inside the clothed person: near 1 when right;
           loose clothes do not lower it)
  iou    = |silhouette AND mask| / |silhouette OR mask|          (lowered by loose clothes and hair, so only a rough guide)
  cover  = |silhouette AND mask| / |mask|                         (share of the person the body fills; < 1 from clothes and hair)
3-D: distance between the model's keypoints and the triangulated keypoints it was fitted to (body + feet 23, hands 42, face 51),
in metres after the scale of prep_emc.py.
Out: <out>/<check dir>/check.json, sheet.jpg (16 views: frame, mesh silhouette tinted, mesh outline green, mask outline red).
--src = the fit folder in <out> (smplx = EasyMocap's own; smplx_v2 = after refine_fit.py); check dir = check / check_<src>.
Cameras: <out>/<src>/cams if refine_fit.py wrote corrected ones, else <data_root>'s. If <data_root>/kp2d exists: kp2d = per view median
distance (px) between the projected model keypoints (body + feet) and the 2-D detections; kp2d_hand / kp2d_face the same for the
42 hand and 51 face points. Views that refine_fit.py held out
(refine.json "held") are also summarised on their own ("held_*": views the fit never saw).

Usage: python check_fit.py <data_root> <out_dir> [--src smplx] [--views 16] [--no-sheet]
"""
import argparse, json, os, sys
from os.path import join

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e36_common import BODY_EST, BODY_GT, FACE_EST, FACE_GT, HAND_EST, HAND_GT, load_k3d, load_model, read_cams  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--src", default="smplx"); ap.add_argument("--no-sheet", action="store_true")
    a = ap.parse_args(); ck_dir = join(a.out, "check" if a.src == "smplx" else f"check_{a.src}")
    cdir = join(a.out, a.src, "cams"); cams = read_cams(cdir if os.path.exists(join(cdir, "extri.yml")) else a.root); names = sorted(cams.keys())
    rj = join(a.out, a.src, "refine.json"); held = set(json.load(open(rj)).get("held", [])) if os.path.exists(rj) else set()
    p = json.load(open(join(a.out, a.src, "000000.json")))[0]
    model = load_model(); dev = model.hand_mean_l.device
    params = {k: torch.tensor(np.array(p[k], np.float32).reshape(1, -1), device=dev) for k in ["poses", "shapes", "expression", "Rh", "Th"]}
    with torch.no_grad():
        V = model(params, return_verts=True, return_tensor=True)[0].detach().cpu().numpy()
        KP = model.keypoints(params, return_tensor=True)[0].detach().cpu().numpy()[:, :3]
    F = np.asarray(model.faces, np.int64)
    k3 = load_k3d(a.out)  # triangulated, 133 ViTPose points

    def kerr(est, gt):
        c = k3[gt, 3] > 0.05 if k3.shape[1] > 3 else np.ones(len(gt), bool)
        d = np.linalg.norm(KP[est] - k3[gt, :3], axis=1)[c]
        return dict(n=int(c.sum()), median_cm=float(np.median(d) * 100) if len(d) else None, max_cm=float(d.max() * 100) if len(d) else None)

    rows = []; tiles = []
    pick = set(np.linspace(0, len(names) - 1, a.views).round().astype(int).tolist())
    for vi, n in enumerate(names):
        c = cams[n]; img = cv2.imread(join(a.root, "images", n, "000000.png")); H, W = img.shape[:2]
        mpath = join(a.root, "masks", n, "000000.png"); M = cv2.imread(mpath, 0) > 127 if os.path.exists(mpath) else None
        Xc = V @ c["R"].T + c["T"].reshape(1, 3); uv = Xc @ c["K"].T; uv = uv[:, :2] / uv[:, 2:3]
        sil = np.zeros((H, W), np.uint8)
        for tri in np.round(uv[F]).astype(np.int32): cv2.fillConvexPoly(sil, tri, 1)   # one by one: fillPoly on many overlapping polygons is even-odd
        sil = sil > 0
        r = dict(view=n, sil_px=int(sil.sum()), held=n in held)
        kf = join(a.root, "kp2d", f"{n}.json")
        if os.path.exists(kf):
            kd = np.array(json.load(open(kf))["keypoints"])
            for tag, est_i, gt_i in (("", BODY_EST, BODY_GT), ("_hand", HAND_EST, HAND_GT), ("_face", FACE_EST, FACE_GT)):
                d2 = kd[gt_i]; ok = d2[:, 2] > 0.4
                Pc = KP[est_i] @ c["R"].T + c["T"].reshape(1, 3); pu = Pc @ c["K"].T; pu = pu[:, :2] / pu[:, 2:3]
                r[f"kp2d{tag}_px"] = float(np.median(np.linalg.norm(pu[ok] - d2[ok, :2], axis=1))) if ok.any() else None
        if M is not None:
            inter = (sil & M).sum()
            r.update(inside=float(inter / max(sil.sum(), 1)), iou=float(inter / max((sil | M).sum(), 1)), cover=float(inter / max(M.sum(), 1)))
        rows.append(r)
        if vi in pick and not a.no_sheet:
            t = img.copy(); t[sil] = (0.55 * t[sil] + 0.45 * np.array([255, 180, 120])).astype(np.uint8)
            cs, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (0, 220, 0), 1)
            if M is not None:
                cm, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cm, -1, (0, 0, 255), 1)
            lab = f"{n}" + (f" in {r['inside']:.2f}" if M is not None else "")
            cv2.putText(t, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(t, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(t)
    ins = np.array([r["inside"] for r in rows if "inside" in r])
    res = dict(n_views=len(rows), inside_median=float(np.median(ins)) if len(ins) else None, inside_min=float(ins.min()) if len(ins) else None,
               inside_min_view=rows[int(np.argmin(ins))]["view"] if len(ins) else None,
               iou_median=float(np.median([r["iou"] for r in rows if "iou" in r])) if len(ins) else None,
               cover_median=float(np.median([r["cover"] for r in rows if "cover" in r])) if len(ins) else None,
               k3d_body=kerr(BODY_EST, BODY_GT), k3d_hands=kerr(HAND_EST, HAND_GT), k3d_face=kerr(FACE_EST, FACE_GT),
               height_m=float(V[:, 1].max() - V[:, 1].min()), shapes=p["shapes"][0], views=rows)
    kp = np.array([r["kp2d_px"] for r in rows if r.get("kp2d_px") is not None])
    if len(kp): res.update(kp2d_median_px=float(np.median(kp)), kp2d_worst_px=float(kp.max()))
    for tag in ("_hand", "_face"):
        x = [r[f"kp2d{tag}_px"] for r in rows if r.get(f"kp2d{tag}_px") is not None]
        if x: res[f"kp2d{tag}_median_px"] = float(np.median(x))
        hx = [r[f"kp2d{tag}_px"] for r in rows if r["held"] and r.get(f"kp2d{tag}_px") is not None]
        if hx: res[f"held_kp2d{tag}_median_px"] = float(np.median(hx))
    if held:
        hr = [r for r in rows if r["held"]]
        res.update(held_n=len(hr), held_inside_median=float(np.median([r["inside"] for r in hr])),
                   held_iou_median=float(np.median([r["iou"] for r in hr])), held_cover_median=float(np.median([r["cover"] for r in hr])))
        if len(kp): res.update(held_kp2d_median_px=float(np.median([r["kp2d_px"] for r in hr])), held_kp2d_worst_px=float(max(r["kp2d_px"] for r in hr)))
    os.makedirs(ck_dir, exist_ok=True)
    json.dump(res, open(join(ck_dir, "check.json"), "w"), indent=1)
    if a.no_sheet: print(json.dumps({k: v for k, v in res.items() if k not in ("views",)})); return
    cols = 8; h, w = tiles[0].shape[:2]; rws = (len(tiles) + cols - 1) // cols
    sheet = np.full((rws * h, cols * w, 3), 255, np.uint8)
    for i, t in enumerate(tiles): sheet[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = t
    cv2.imwrite(join(ck_dir, "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({k: v for k, v in res.items() if k not in ("views",)}))


if __name__ == "__main__":
    main()
