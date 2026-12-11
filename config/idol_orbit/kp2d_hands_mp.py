"""E36: hand keypoints from a zoomed crop of each hand (MediaPipe Hand Landmarker), for the refinement's finger fit.

Why (README "Hands: the V sign"): ViTPose reads hands from the whole-body crop (one heatmap cell ~ 11 px; a hand ~ 40 px). On ov026's
V sign it put the thumb on a raised finger in the clear front views, and in side / back views its hand points lay along the arm or on
the shoulder; the fit followed them and the hand prior smoothed the rest into a relaxed hand.
Here, per view and hand:
  crop    centred on that hand of the current SMPL-X fit projected with that view's camera (consistent across views, unlike
          ViTPose's hand points), side = 2.5 x the projected hand's extent (at least 22 px extent), scaled to 256 px
  detect  MediaPipe Hand Landmarker (palm detection + 21 landmarks, the COCO-WholeBody / OpenPose order: wrist, thumb 1-4, index
          1-4, middle, ring, pinky), up to 2 hands in the crop
  keep    the detection whose wrist is nearest this hand's fitted wrist, if within 1.0 x the hand's extent and nearer to it than
          to the other fitted wrist (so the other hand in the crop is not taken); MediaPipe's left / right label is not used (on
          ov026's V sign it flipped with the crop size). Confidence = MediaPipe's handedness score; otherwise confidence 0 in this
          view (occluded, out of frame, not found)
Out: <root>/kp2d_hands/<view>.json  {"left": 21 x [x, y, conf], "right": ..., "found": {...}} in frame pixels.
Run with an env that has mediapipe + torch (local: /media/cgvmis418/2TBSSD1/conda-envs/comfyui; EMC_ROOT = EasyMocap copy).
Usage: python kp2d_hands_mp.py <data_root> <fit json> <cams dir> [--task hand_landmarker.task] [--views f000 ...]
"""
import argparse, json, os, sys

import cv2
import numpy as np
import torch
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e36_common import load_model, load_params, read_cams, to_torch  # noqa: E402

TASK = "/media/cgvmis418/2TBSSD1/ComfyUI/custom_nodes/comfyui_controlnet_aux/src/custom_controlnet_aux/mesh_graphormer/hand_landmarker.task"
HANDS = {"left": 25, "right": 46}       # model keypoints 25-45 / 46-66 (index 0 of each = wrist)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("fit"); ap.add_argument("cams")
    ap.add_argument("--task", default=TASK); ap.add_argument("--views", nargs="*"); ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=a.task), num_hands=2, min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2))
    m = load_model("cpu")
    with torch.no_grad(): KP = m(to_torch(load_params(a.fit), "cpu"), return_verts=False, return_tensor=True)[0][:, :3].numpy().astype(np.float64)
    cams = read_cams(a.cams); views = a.views or sorted(cams)
    os.makedirs(os.path.join(a.root, "kp2d_hands"), exist_ok=True); found = {"left": 0, "right": 0}
    for n in views:
        c = cams[n]; img = cv2.imread(os.path.join(a.root, "images", n, "000000.png"))
        u = (KP @ c["R"].T + c["T"].reshape(1, 3)) @ c["K"].T; u = u[:, :2] / u[:, 2:]
        out = {"found": {}}
        for side, k0 in HANDS.items():
            other = u[HANDS["right" if side == "left" else "left"]]
            P = u[k0:k0 + 21]; ctr = (P.min(0) + P.max(0)) / 2; ext = max((P.max(0) - P.min(0)).max(), 22.0); s = 2.5 * ext
            Z = a.size / s; M = np.array([[Z, 0, a.size / 2 - Z * ctr[0]], [0, Z, a.size / 2 - Z * ctr[1]]], np.float32)
            crop = cv2.warpAffine(img, M, (a.size, a.size), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128))
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            best, bd = None, 1e9
            for lm, hd in zip(r.hand_landmarks, r.handedness):
                q = (np.array([[p.x * a.size, p.y * a.size] for p in lm]) - [M[0, 2], M[1, 2]]) / Z
                d = np.linalg.norm(q[0] - P[0])
                if d < 1.0 * ext and d < np.linalg.norm(q[0] - other) and d < bd: best, bd = (q, hd[0].score), d
            if best is None:
                out[side] = np.concatenate([P, np.zeros((21, 1))], 1).round(3).tolist(); out["found"][side] = False; continue
            q, sc = best; out[side] = np.concatenate([q, np.full((21, 1), sc)], 1).round(3).tolist(); out["found"][side] = True
            found[side] += 1
        json.dump(out, open(os.path.join(a.root, "kp2d_hands", f"{n}.json"), "w"))
    print(json.dumps(dict(root=a.root, views=len(views), found=found)))


if __name__ == "__main__":
    main()
