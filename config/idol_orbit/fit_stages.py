"""E36: run the lab's SMPL-X fitting stages on saved triangulated keypoints (no detection / matching / Docker needed), from several
starting poses, keeping the best.

Same code as emc's at_final: myeasymocap.io.model.SMPLXLoader + the stages of <meta yml> (init_params, fitShape, init_RT,
fit_body_pose, fit_hands, fit_face) with their repeats, run in order like myeasymocap.stages.basestage.StageForFittingEach; the
person's keypoints3d = <out>/keypoints3d_raw/000000.png.json (the 133 triangulated ViTPose points; with one frame the collect stage
passes them on unchanged). Needs the lab's EasyMocap code (EMC_ROOT, default /workspace/EasyMocap).

Why several starts (E36 README, "Face and hands"): from EasyMocap's start (T-pose arms) the L-BFGS fit can settle with an arm in a
wrong configuration (a raised arm: right elbow 10-39 cm from its triangulated point in all 10 local runs, while the wrist matches),
and which one it finds changes with tiny numeric differences (CPU threads, GPU). Starts (--inits):
  default   EasyMocap's own (init_params: zero pose)
  apose     arms down 70 deg (shoulders about z), elbows straight
  gmm       the body prior's mean pose (CMU GMM, weighted mean of the 63 body values)
  file:<json>  the body pose of an earlier fit (e.g. round v1's)
Each start runs all stages (the start pose is set after init_params); kept = the lowest confidence-weighted mean squared distance of
the 23 body + feet keypoints (what fit_body_pose minimises), reported with the worst confident body point.
Out: <out>/<dst>/000000.json (EasyMocap's layout, full precision) + <out>/<dst>/starts.json.

Usage: python fit_stages.py <out dir> <meta yml, relative to EMC_ROOT> <dst subdir> [--inits default apose gmm file:...]
"""
import argparse, json, os, pickle, sys, time

import numpy as np
import torch

EMC = os.environ.get("EMC_ROOT", "/workspace/EasyMocap")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [EMC, HERE]
if not torch.cuda.is_available():   # the stage code marks NVTX ranges; no-ops without a GPU (no effect on the fit)
    torch.cuda.nvtx.range_push = lambda *a, **k: None; torch.cuda.nvtx.range_pop = lambda *a, **k: None
from easymocap.config import Config, load_object  # noqa: E402
from myeasymocap.io.model import SMPLXLoader  # noqa: E402
from e36_common import BODY_EST, BODY_GT, load_k3d, load_params, save_params  # noqa: E402


def start_pose(kind):
    """body pose values 3:66 (SMPL-X joints 1-21) for a start, or None for EasyMocap's own."""
    if kind == "default": return None
    if kind == "apose":
        b = np.zeros(63, np.float32); b[3 * 15 + 2] = -1.2; b[3 * 16 + 2] = 1.2   # joints 16 / 17 (L / R shoulder) -> 15 / 16 in 1..21
        return b
    if kind == "gmm":
        g = pickle.loads(open(os.path.join(EMC, "easymocap/multistage/gmm_08.pkl"), "rb").read().replace(b"\r\n", b"\n"), encoding="latin1")
        return (g["weights"] @ g["means"])[:63].astype(np.float32)
    if kind.startswith("file:"):
        return load_params(kind[5:])["poses"].ravel()[3:66].astype(np.float32)
    raise ValueError(kind)


def as_np(v):
    return (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))


def run_once(stages, model, k3, kind):
    ret = {"model": model}
    for key, val in stages.items():
        if val["module"] == "skip": continue
        st = load_object(val["module"], val["args"])
        for it in range(val.get("repeat", 1)):
            st.iter = it
            inputs = {k: k3 for k in val.get("key_from_data", [])}
            inputs.update({k: ret[k] for k in val.get("key_from_previous", [])})
            out = st(**inputs)
            if out is not None: ret.update(out)
        if key == "init_params" and start_pose(kind) is not None:
            p = {k: as_np(v).copy() for k, v in ret["params"].items()}; p["poses"][..., 3:66] = start_pose(kind); ret["params"] = p
    p = {k: as_np(v).reshape(1, -1).astype(np.float64) for k, v in ret["params"].items() if k in ("poses", "shapes", "expression", "Rh", "Th")}
    with torch.no_grad():
        K = as_np(model({k: torch.tensor(v, dtype=torch.float32) for k, v in p.items()})["keypoints"])[0][:, :3]
    g = k3[0, BODY_GT]; d2 = ((K[BODY_EST] - g[:, :3]) ** 2).sum(1); c = g[:, 3]
    worst = np.sqrt(d2) * 100; worst[c < 0.5] = 0
    return p, dict(start=kind, body_err=float((d2 * c).sum() / c.sum()), body_rms_cm=float(np.sqrt((d2 * c).sum() / c.sum()) * 100),
                   worst_cm=float(worst.max()), worst_point=int(worst.argmax()), jaw=np.round(p["poses"][0, 66:69], 3).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("meta"); ap.add_argument("dst")
    ap.add_argument("--inits", nargs="+", default=["default", "apose", "gmm"])
    a = ap.parse_args(); t0 = time.time()
    os.chdir(EMC)
    k3 = load_k3d(a.out).astype(np.float32)[None]                     # (1 frame, 133, 4)
    model = SMPLXLoader(model_path="data/smplx/smplx/SMPLX_NEUTRAL.pkl", regressor_path="data/smplx/J_regressor_body25_smplx.txt")()["model"]
    # each start gets a fresh config and keypoint array: the stages change them in place (a second start in the same process
    # otherwise ended exactly where the first did)
    runs = [run_once(Config.load(a.meta), model, k3.copy(), kind) for kind in a.inits]
    best = int(np.argmin([r[1]["body_err"] for r in runs]))
    save_params(os.path.join(a.out, a.dst, "000000.json"), runs[best][0], extra=dict(meta=a.meta, start=a.inits[best]))
    info = dict(meta=a.meta, chosen=a.inits[best], starts=[r[1] for r in runs], seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(a.out, a.dst, "starts.json"), "w"), indent=1)
    print(json.dumps(dict(dst=a.dst, chosen=info["chosen"], starts=[(r["start"], round(r["body_rms_cm"], 2), round(r["worst_cm"], 1)) for r in info["starts"]],
                          seconds=info["seconds"])))


if __name__ == "__main__":
    main()
