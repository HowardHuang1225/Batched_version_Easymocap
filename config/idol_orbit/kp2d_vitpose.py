"""E36: 2-D whole-body keypoints (133, COCO-WholeBody, as EasyMocap's ViTPose) for every view of one HumanOrbit video.

Model: ViTPose-L whole-body ONNX (ComfyUI models/detection/vitpose-l-wholebody.onnx, the one Wan-Animate preprocessing uses).
One person per frame, so the box is the person mask's box (no detector). Standard top-down crop: box centre, 1.25 x padding,
192 x 256 aspect, ImageNet normalisation; heatmap argmax + quarter-pixel shift toward the larger neighbour; confidence = heatmap peak.
Out: <root>/kp2d/<view>.json  {"keypoints": 133 x [x, y, conf]} (pixels of the original frame).

Usage: python kp2d_vitpose.py <data_root> [--onnx path] [--flip]
"""
import argparse, json, os
from os.path import join

import cv2
import numpy as np
import onnxruntime as ort

ONNX = "/media/cgvmis418/2TBSSD1/ComfyUI/models/detection/vitpose-l-wholebody.onnx"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
IW, IH = 192, 256


def box_from_mask(M):
    ys, xs = np.nonzero(M); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32); w, h = (x1 - x0 + 1), (y1 - y0 + 1)
    if w * IH > h * IW: h = w * IH / IW
    else: w = h * IW / IH
    return c, np.array([w, h], np.float32) * 1.25


def affine(c, s):
    """original -> crop (192 x 256)."""
    sx = IW / s[0]
    return np.array([[sx, 0, IW / 2 - sx * c[0]], [0, sx, IH / 2 - sx * c[1]]], np.float32)


def decode(hm):
    J, h, w = hm.shape; flat = hm.reshape(J, -1); idx = flat.argmax(1); conf = flat.max(1)
    x, y = (idx % w).astype(np.float32), (idx // w).astype(np.float32)
    for j in range(J):
        xi, yi = int(x[j]), int(y[j])
        if 0 < xi < w - 1: x[j] += 0.25 * np.sign(hm[j, yi, xi + 1] - hm[j, yi, xi - 1])
        if 0 < yi < h - 1: y[j] += 0.25 * np.sign(hm[j, yi + 1, xi] - hm[j, yi - 1, xi])
    return np.stack([x * IW / w, y * IH / h], 1), conf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--onnx", default=ONNX)
    a = ap.parse_args()
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count() or 4
    prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(a.onnx, so, providers=prov); inp = sess.get_inputs()[0].name
    views = sorted(os.listdir(join(a.root, "images"))); os.makedirs(join(a.root, "kp2d"), exist_ok=True)
    for n in views:
        img = cv2.imread(join(a.root, "images", n, "000000.png")); M = cv2.imread(join(a.root, "masks", n, "000000.png"), 0) > 127
        c, s = box_from_mask(M); A = affine(c, s)
        crop = cv2.warpAffine(img, A, (IW, IH), flags=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255
        x = ((crop - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        hm = sess.run(None, {inp: x})[0][0]
        xy, conf = decode(hm)
        Ai = cv2.invertAffineTransform(A); xy = xy @ Ai[:, :2].T + Ai[:, 2]
        json.dump(dict(keypoints=np.concatenate([xy, conf[:, None]], 1).round(3).tolist(), box_center=c.tolist(), box_size=s.tolist()),
                  open(join(a.root, "kp2d", f"{n}.json"), "w"))
    print(f"{a.root}: {len(views)} views -> kp2d/")


if __name__ == "__main__":
    main()
