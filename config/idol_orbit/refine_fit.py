"""E36 step after EasyMocap's SMPL-X fit: refine body + cameras against every view's 2-D keypoints and person mask.

Why (round v1, auto01): EasyMocap's triangulated keypoints reprojected into the views miss the 2-D detections by 9.9 px median
(worst view 22 px); a per-view zoom 0.93-1.07 + shift up to 13 px removes much of it. The Omega cameras disagree with the frames
by a few % per view, so one body cannot fit all views (back views looked too wide), and the girth stayed at SMPL-X's mean because
the fit used keypoints only.

Inputs = what every HumanOrbit video has (no reference fit is used): EasyMocap's fit (start), cameras (metres), 2-D whole-body
keypoints per view (kp2d_vitpose.py), person masks.
Free: SMPL-X betas, Rh, Th, root + body pose, jaw and fingers (--free-jaw / --free-hands; eyes and expression kept), and per view a
small camera correction (rotation w_v, translation t_v in the camera frame: X_cam' = exp(w_v) X_cam + t_v).
Shape: betas move with the 2-D keypoints and the masks, held loosely by a bone-length term (weight 0.05) to EasyMocap's lengths.
Chosen on the 10 round-v1 videos by the held-out views (E36 README, round v2 bench): bone weight 1 kept the betas at the mean
(girth unchanged); no bone term at all moved 0042's proportions away from THuman's fit (7.8 -> 12.0 mm).
Terms (image terms in pixels):
  kp2d    projected model keypoints vs 2-D detections (body + feet, hands, face), confidence-weighted, robust
  inside  every SMPL-X vertex should project inside the view's person mask (a body is inside its clothes); outside distance from
          the mask's distance transform, robust. Cameras are held fixed in this term (cameras come from keypoints only)
  fill    (--w-fill > 0) mask contour points within --cap px of the body pull the nearest vertex outward (truncated, so loose
          clothes and hair further away give no pull)
  bone    the 21 SMPL-X body bone lengths (rest pose) near the EasyMocap fit's (cm^2)
  priors  betas L2; pose close to EasyMocap's; camera corrections small, smooth along the orbit, zero mean (gauge);
          jaw: e36_losses.JawPrior (opening loose, sideways firm); fingers: e36_losses.HandPrior (SMPL-X hand PCA, toward the mean
          hand) + the same whitened distance to EasyMocap's fingers (--w-hand-init)
Hand start (--hand-kp mp): MediaPipe's hand points of all views where a hand was found are triangulated (weighted DLT, views more
than 20 px off dropped, >= 3 views); wrist rotation + fingers are fitted to these 3-D points (with the hand prior) from 7 wrist twists
(current; 90 / 180 deg about each wrist axis), keeping the best, before the 2-D fit. Why: EasyMocap had fitted ov026's V-sign hand
turned the wrong way about the forearm (from ViTPose's mislabelled points), and in 2-D the robust loss gives such a hand no pull.
--holdout k: views with index % k == k // 2 give no keypoints / mask to the fit (their camera correction comes only from the
smoothness prior); the check then scores them as unseen views.
Out: <out>/<dst>/000000.json (EasyMocap's layout), <out>/<dst>/cams/{intri,extri}.yml (corrected), <out>/<dst>/refine.json.

Usage: python refine_fit.py <data_root> <out_dir> [--dst smplx_v2] [--holdout 4] [weights ...]
"""
import argparse, json, os, time
from os.path import join

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

from e36_common import (BODY_EST, BODY_GT, FACE_EST, FACE_GT, HAND_EST, HAND_GT, load_model, load_params, read_cams,
                        save_params, to_torch)
from e36_losses import HandPrior, JawPrior


def gmof(d2, s):
    return s * s * d2 / (s * s + d2)


def rodrigues(w):
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-8); k = w / th
    Kx = torch.zeros(w.shape[0], 3, 3, device=w.device)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx = Kx - Kx.transpose(1, 2); s, c = th.sin()[..., None], th.cos()[..., None]
    return torch.eye(3, device=w.device)[None] + s * Kx + (1 - c) * Kx @ Kx


def write_cams(d, names, K, R, T):
    os.makedirs(d, exist_ok=True)
    def mat(n, M):
        M = np.asarray(M, np.float64); r, c = M.shape if M.ndim == 2 else (M.shape[0], 1)
        return f"{n}: !!opencv-matrix\n   rows: {r}\n   cols: {c}\n   dt: d\n   data: [ {', '.join(f'{v:.10g}' for v in M.reshape(-1))} ]\n"
    head = "%YAML:1.0\n---\nnames:\n" + "".join(f'   - "{n}"\n' for n in names)
    intri = "".join(mat(f"K_{n}", K[i]) + mat(f"dist_{n}", np.zeros((5, 1))) for i, n in enumerate(names))
    extri = "".join(mat(f"R_{n}", cv2.Rodrigues(R[i])[0]) + mat(f"Rot_{n}", R[i]) + mat(f"T_{n}", T[i].reshape(3, 1)) for i, n in enumerate(names))
    open(join(d, "intri.yml"), "w").write(head + intri); open(join(d, "extri.yml"), "w").write(head + extri)


def triangulate(Ps, xs, ws, max_px=20.0):
    """weighted DLT of one point from views (P 3x4, x (2,), w); drops views > max_px off once. -> (X, n views) or (None, 0)."""
    idx = [i for i in range(len(Ps)) if ws[i] > 0]
    for _ in range(2):
        if len(idx) < 3: return None, 0
        A = np.concatenate([ws[i] * np.stack([xs[i][0] * Ps[i][2] - Ps[i][0], xs[i][1] * Ps[i][2] - Ps[i][1]]) for i in idx])
        X = np.linalg.svd(A)[2][-1]; X = X[:3] / X[3]
        err = {i: np.linalg.norm((lambda u: u[:2] / u[2])(Ps[i] @ np.append(X, 1)) - xs[i]) for i in idx}
        keep = [i for i in idx if err[i] <= max_px]
        if len(keep) == len(idx): break
        idx = keep
    return (X, len(idx)) if len(idx) >= 3 else (None, 0)


def rot_about(axis, deg):
    v = np.zeros(3); v[axis] = np.radians(deg); return cv2.Rodrigues(v)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--src", default="smplx"); ap.add_argument("--dst", default="smplx_v2")
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--iters", type=int, default=600); ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--refine-cams", type=int, default=1); ap.add_argument("--free-pose", type=int, default=1)
    ap.add_argument("--w-kp", type=float, default=1.0); ap.add_argument("--sig-kp", type=float, default=10.0)
    ap.add_argument("--kp-conf", type=float, default=0.4)
    ap.add_argument("--w-in", type=float, default=1.0); ap.add_argument("--sig-in", type=float, default=8.0)
    ap.add_argument("--w-fill", type=float, default=0.0); ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--fill-views", type=int, default=24); ap.add_argument("--fill-pts", type=int, default=300)
    ap.add_argument("--w-beta", type=float, default=0.05); ap.add_argument("--w-pose", type=float, default=20.0)
    ap.add_argument("--w-cam", type=float, default=0.01); ap.add_argument("--w-smooth", type=float, default=1.0)
    ap.add_argument("--w-gauge", type=float, default=100.0); ap.add_argument("--w-bone", type=float, default=0.05)
    ap.add_argument("--kp-betas", type=int, default=1)   # 0 = the 2-D keypoint term does not move the betas
    # jaw kept from EasyMocap by default: the 2-D lip points come from a whole-body crop (one heatmap cell ~ 11 px, a mouth ~ 12 px
    # wide) and opened closed full lips (ov026 9 deg); EasyMocap's jaw is fitted to the same points triangulated over all views
    ap.add_argument("--free-jaw", type=int, default=0); ap.add_argument("--free-hands", type=int, default=1)
    ap.add_argument("--w-jaw", type=float, default=1.0); ap.add_argument("--w-open", type=float, default=1.0)
    ap.add_argument("--w-side", type=float, default=10.0)
    ap.add_argument("--w-hand-prior", type=float, default=0.5); ap.add_argument("--w-hand-init", type=float, default=0.5)
    # hand points: vitpose = the whole-body ViTPose points (kp2d/); mp = MediaPipe on zoomed hand crops (kp2d_hands/, kp2d_hands_mp.py;
    # ViTPose mislabelled ov026's V sign and misplaced hands in side views); --w-hand = weight of one hand point vs a body point (1)
    ap.add_argument("--hand-kp", default="vitpose", choices=["vitpose", "mp"]); ap.add_argument("--w-hand", type=float, default=0.5)
    # hand points only from views within this many frames of frame 0 (the input photo's camera); 0 = all views. ov026's V sign is
    # seen as a V only near the front; side / back views read an open hand (generated frames, or folded fingers hidden)
    ap.add_argument("--hand-views", type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); torch.manual_seed(0); np.random.seed(0)

    model = load_model(); dev = model.hand_mean_l.device
    cams = read_cams(a.root); names = sorted(cams); nv = len(names)
    held = [i for i in range(nv) if a.holdout and i % a.holdout == a.holdout // 2]; used = [i for i in range(nv) if i not in held]
    p0 = load_params(join(a.out, a.src, "000000.json")); P0 = to_torch(p0, dev)
    est = BODY_EST + HAND_EST + FACE_EST; gt = BODY_GT + HAND_GT + FACE_GT
    wpart = np.array([1.0] * len(BODY_EST) + [a.w_hand] * len(HAND_EST) + [0.25] * len(FACE_EST), np.float32)

    Ks, Rs, Ts, D, C, KP2 = [], [], [], [], [], []
    for n in names:
        M = cv2.imread(join(a.root, "masks", n, "000000.png"), 0) > 127
        Ks.append(cams[n]["K"]); Rs.append(cams[n]["R"]); Ts.append(cams[n]["T"].reshape(3))
        D.append(cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 5))
        cs, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        pts = np.concatenate([c.reshape(-1, 2) for c in cs if len(c) >= 20], 0).astype(np.float32)
        C.append(pts[np.linspace(0, len(pts) - 1, min(a.fill_pts, len(pts))).astype(int)])
        kp = np.array(json.load(open(join(a.root, "kp2d", f"{n}.json")))["keypoints"], np.float32)
        if a.hand_kp == "mp":
            h = json.load(open(join(a.root, "kp2d_hands", f"{n}.json"))); kp[91:133] = np.array(h["left"] + h["right"], np.float32)
        KP2.append(kp[gt])
    H, W = D[0].shape
    f32 = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=dev)
    K, R, T, D, KP2 = f32(Ks), f32(Rs), f32(Ts), f32(D)[:, None], f32(KP2)
    if a.hand_views > 0:
        far = [i for i in range(nv) if min(i, nv - i) > a.hand_views]
        KP2[far, len(BODY_GT):len(BODY_GT) + len(HAND_GT), 2] = 0
    kw = (KP2[..., 2] > a.kp_conf).float() * KP2[..., 2] * f32(wpart)[None]
    kw[held] = 0; kw = kw / kw.sum()
    vmask = torch.zeros(nv, device=dev); vmask[used] = 1
    Cpts = [f32(c) for c in C]
    fmean = float(K[:, 0, 0].mean())

    free = dict(shapes=P0["shapes"].clone(), Rh=P0["Rh"].clone(), Th=P0["Th"].clone(), body=P0["poses"][:, :66].clone(),
                jaw=P0["poses"][:, 66:69].clone(), hands=P0["poses"][:, 75:165].clone(),
                w=torch.zeros(nv, 3, device=dev), t=torch.zeros(nv, 3, device=dev))
    on = dict(shapes=True, Rh=bool(a.free_pose), Th=bool(a.free_pose), body=bool(a.free_pose), jaw=bool(a.free_jaw),
              hands=bool(a.free_hands), w=bool(a.refine_cams), t=bool(a.refine_cams))
    lrs = dict(shapes=a.lr, Rh=a.lr * 0.3, Th=a.lr * 0.2, body=a.lr * 0.3, jaw=a.lr * 0.3, hands=a.lr * 0.5, w=a.lr * 0.05, t=a.lr * 0.5)
    hand_prior, jaw_prior = HandPrior().to(dev), JawPrior(a.w_open, a.w_side).to(dev)
    with torch.no_grad(): c0l, c0r = hand_prior.coefficients(P0["poses"])
    for k, x in free.items(): x.requires_grad_(on[k])
    opt = torch.optim.Adam([dict(params=[x], lr=lrs[k]) for k, x in free.items() if on[k]])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=0)

    def params(detach_shape=False):
        return dict(poses=torch.cat([free["body"], free["jaw"], P0["poses"][:, 69:75], free["hands"]], 1),
                    shapes=free["shapes"].detach() if detach_shape else free["shapes"],
                    expression=P0["expression"], Rh=free["Rh"], Th=free["Th"])

    parents = [int(x) for x in np.asarray(model.parents.cpu() if torch.is_tensor(model.parents) else model.parents)[1:22]]
    Jreg = model.J_regressor

    def bones(shapes):
        z = torch.zeros(1, 3, device=dev)
        V0 = model(dict(poses=torch.zeros(1, 165, device=dev), shapes=shapes, expression=P0["expression"], Rh=z, Th=z),
                   return_verts=True, return_tensor=True)[0]
        J = Jreg.to(V0.dtype) @ V0
        return (J[1:22] - J[parents]).norm(dim=1)

    with torch.no_grad(): bone0 = bones(P0["shapes"])

    def cam_RT(detach=False):
        w, t = (free["w"].detach(), free["t"].detach()) if detach else (free["w"], free["t"])
        dR = rodrigues(w); return dR @ R, torch.einsum("cij,cj->ci", dR, T) + t

    def project(X, Rc, Tc):
        Xc = torch.einsum("cij,pj->cpi", Rc, X) + Tc[:, None]; z = Xc[..., 2].clamp(min=1e-3)
        return K[:, None, 0, 0] * Xc[..., 0] / z + K[:, None, 0, 2], K[:, None, 1, 1] * Xc[..., 1] / z + K[:, None, 1, 2]

    def outside_px(u, v):
        g = torch.stack([(2 * u + 1) / W - 1, (2 * v + 1) / H - 1], -1)[:, None]
        d = Fn.grid_sample(D, g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, 0]
        return d + u.clamp(max=0).abs() + (u - (W - 1)).clamp(min=0) + v.clamp(max=0).abs() + (v - (H - 1)).clamp(min=0)

    def terms(fill_views=None):
        pr = params(); V = model(pr, return_verts=True, return_tensor=True)[0]
        KP = model(params(detach_shape=not a.kp_betas), return_verts=False, return_tensor=True)[0][:, :3][est]
        Rc, Tc = cam_RT(); u, v = project(KP, Rc, Tc)
        e2 = (u - KP2[..., 0]) ** 2 + (v - KP2[..., 1]) ** 2
        t = dict(kp2d=(kw * gmof(e2, a.sig_kp)).sum())
        Rd, Td = cam_RT(detach=True); uv_u, uv_v = project(V, Rd, Td)
        t["inside"] = (gmof(outside_px(uv_u, uv_v) ** 2, a.sig_in).mean(1) * vmask).sum() / vmask.sum()
        if a.w_fill > 0:
            vs = fill_views if fill_views is not None else used; out = []
            for c in vs:
                d = torch.cdist(Cpts[c][None], torch.stack([uv_u[c], uv_v[c]], -1)[None])[0].min(1)[0]; out.append(d)
            t["fill"] = (torch.cat(out).clamp(max=a.cap) ** 2).mean()
        t["beta"] = (free["shapes"] ** 2).sum()
        t["bone"] = (((bones(free["shapes"]) - bone0) * 100) ** 2).sum()
        t["pose"] = ((free["body"] - P0["poses"][:, :66]) ** 2).sum()
        po = pr["poses"]; t["jaw"] = jaw_prior({"poses": po}); t["hand_prior"] = hand_prior({"poses": po})
        cl, cr = hand_prior.coefficients(po); t["hand_init"] = ((cl - c0l) ** 2).sum() + ((cr - c0r) ** 2).sum()
        # corrections in pixels: rotation and sideways shift move the image by f * angle; a shift along the view axis zooms it by
        # t_z / z, i.e. ~ t_z / z * 300 px at the head / feet
        cw = free["w"] * fmean; ct = free["t"] * torch.tensor([fmean, fmean, 300.0], device=dev) / T[:, 2:3]
        t["cam"] = (cw ** 2).sum(1).mean() + (ct ** 2).sum(1).mean()
        t["smooth"] = ((cw[1:] - cw[:-1]) ** 2).sum(1).mean() + ((ct[1:] - ct[:-1]) ** 2).sum(1).mean()
        t["gauge"] = (cw.mean(0) ** 2).sum() + (ct.mean(0) ** 2).sum()
        return t

    hand_start = {}
    if a.hand_kp == "mp" and a.free_hands:
        Ps = [Ks[i] @ np.hstack([Rs[i], Ts[i].reshape(3, 1)]) for i in range(nv)]
        KPn = KP2.cpu().numpy(); conf = KPn[..., 2].copy(); conf[held] = 0
        for side, (g0, e0, wj, h0) in {"left": (23, 25, 60, 0), "right": (44, 46, 63, 45)}.items():
            # g0: first of this hand's 21 points in the gt list (body 23, then left 21, right 21); e0: model hand points; wj: wrist
            T3, nviews = [], []
            for j in range(21):
                X, nvw = triangulate(Ps, KPn[:, g0 + j, :2], np.where(conf[:, g0 + j] > a.kp_conf, conf[:, g0 + j], 0))
                T3.append(X); nviews.append(nvw)
            ok = np.array([x is not None for x in T3])
            if ok.sum() < 15: hand_start[side] = dict(points=int(ok.sum()), used=False); continue
            T3 = torch.tensor(np.array([x if x is not None else np.zeros(3) for x in T3]), dtype=torch.float32, device=dev)
            okt = torch.tensor(ok, device=dev)
            best = None
            w0 = free["body"].detach()[0, wj:wj + 3].cpu().numpy(); R0 = cv2.Rodrigues(w0.astype(np.float64))[0]
            starts = [np.eye(3)] + [rot_about(ax, d) for ax in range(3) for d in (90, 180)]
            for R_ in starts:
                wv = torch.tensor(cv2.Rodrigues(R0 @ R_)[0].ravel(), dtype=torch.float32, device=dev, requires_grad=True)
                hv = free["hands"].detach()[:, h0:h0 + 45].clone().requires_grad_(True)
                op = torch.optim.Adam([wv, hv], lr=0.02)
                for it in range(250):
                    body = free["body"].detach().clone(); body[0, wj:wj + 3] = wv
                    hands = free["hands"].detach().clone(); hands[:, h0:h0 + 45] = hv
                    po = torch.cat([body, free["jaw"].detach(), P0["poses"][:, 69:75], hands], 1)
                    Kh = model(dict(poses=po, shapes=free["shapes"].detach(), expression=P0["expression"], Rh=free["Rh"].detach(),
                                    Th=free["Th"].detach()), return_verts=False, return_tensor=True)[0][e0:e0 + 21, :3]
                    err = ((Kh - T3) ** 2).sum(1)[okt].mean()
                    loss = err + 1e-4 * a.w_hand_prior * hand_prior({"poses": po})
                    op.zero_grad(); loss.backward(); op.step()
                e = float(err.detach().sqrt()) * 100
                if best is None or e < best[0]: best = (e, wv.detach().clone(), hv.detach().clone())
            with torch.no_grad():
                free["body"][0, wj:wj + 3] = best[1]; free["hands"][:, h0:h0 + 45] = best[2]
            hand_start[side] = dict(points=int(ok.sum()), views_median=int(np.median([n for n in nviews if n])), rms_cm=round(best[0], 2), used=True)
        with torch.no_grad(): c0l, c0r = hand_prior.coefficients(params()["poses"])   # stay-near term now pulls to the hand start
        P0["poses"] = torch.cat([free["body"], P0["poses"][:, 66:]], 1).detach()       # pose prior centred on the new wrists

    Wt = dict(kp2d=a.w_kp, inside=a.w_in, fill=a.w_fill, beta=a.w_beta, pose=a.w_pose, cam=a.w_cam, smooth=a.w_smooth, gauge=a.w_gauge,
              bone=a.w_bone, jaw=a.w_jaw, hand_prior=a.w_hand_prior, hand_init=a.w_hand_init)
    rep = lambda t: {k: round(float(v), 5) for k, v in t.items()}
    with torch.no_grad(): before = rep(terms())
    for it in range(a.iters):
        fv = np.random.choice(used, min(a.fill_views, len(used)), replace=False).tolist() if a.w_fill > 0 else None
        opt.zero_grad(); t = terms(fv); sum(Wt[k] * x for k, x in t.items()).backward(); opt.step(); sched.step()
    with torch.no_grad():
        after = rep(terms()); Rc, Tc = cam_RT()
    res = {k: x.detach().cpu().numpy().astype(np.float64) for k, x in params().items()}
    save_params(join(a.out, a.dst, "000000.json"), res)
    write_cams(join(a.out, a.dst, "cams"), names, K.cpu().numpy(), Rc.cpu().numpy(), Tc.cpu().numpy())
    cw = (free["w"].detach().norm(dim=1) * 180 / np.pi).cpu().numpy(); ct = (free["t"].detach().norm(dim=1) * 100).cpu().numpy()
    info = dict(args=vars(a), held=[names[i] for i in held], hand_start=hand_start, before=before, after=after, betas_before=p0["shapes"].ravel().tolist(),
                betas_after=res["shapes"].ravel().tolist(), cam_rot_deg=dict(median=float(np.median(cw)), max=float(cw.max())),
                cam_t_cm=dict(median=float(np.median(ct)), max=float(ct.max())), seconds=round(time.time() - t0, 1))
    json.dump(info, open(join(a.out, a.dst, "refine.json"), "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("before", "after", "hand_start", "cam_rot_deg", "cam_t_cm", "seconds")} | dict(betas=[round(b, 2) for b in info["betas_after"]])))


if __name__ == "__main__":
    main()
