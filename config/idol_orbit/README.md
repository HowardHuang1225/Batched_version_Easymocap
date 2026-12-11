# config/idol_orbit: SMPL-X for one-frame multi-view orbit videos

SMPL-X fits for generated orbit videos of one still person (HumanOrbit), as training data for IDOL. Every video frame is one camera at
one time instant (81 views, `--ranges 0 1 1`). Cameras are estimated per frame (VGGT-Omega) in the scan's units, so the person's size
is set from the triangulated limb lengths.

## The SMPL-X fix (also applied to `config/mvmp/meta_fit_SMPLX_face.yml` and `meta_fit_SMPLX.yml`)
In this fork the SMPL-X `poses` hold 165 values with the root at 0:3. The fitting configs used
`easymocap.multistage.gmm.GMMPrior` with `start: 0, end: 69`, but that GMM covers SMPL's 69 body-pose values *without* the root
(EasyMocap's default is 3:72). So every body joint was scored with its neighbour's distribution, and the jaw (`poses[66:69]`) with
SMPL's right hand, whose mean is a sideways roll. On 10 test videos the fitted jaws rolled 7-33 deg (skewed chin and lips).
Also the jaw was nearly free in `fit_face` (regPose 0.05 on all axes), and the fingers had no anatomical prior (they stayed at the
mean hand: the hand-keypoint loss is a mean over 42 points, regPose a sum over all angles).

`myeasymocap/operations/prior_smplx.py`:
- `GMMPriorBody`: the same CMU GMM, only the 21 body joints, aligned (`poses[3:66]` vs the GMM's first 63 values).
- `HandPrior`: SMPL-X's own hand PCA as a Gaussian prior over the 45 finger values per hand.
- `JawPrior`: opening loose; sideways roll and closing past rest firm.

Config changes: `GMMPriorBody` in all stages (same weight); jaw and eyes pinned in `fit_body_pose`; `fit_hands` / `fit_face`:
`hand_prior` 0.05, `k3d_hands` 10000, finger regPose 0.1; `fit_face`: jaw regPose 0 + `jaw_prior`.
Tested on one-frame orbit videos only (results below); the multi-frame path (smooth losses) is unchanged but was not re-run.

## Files
| file | what |
|---|---|
| `orbit_smplx.yml`, `orbit_smplx_v3.yml` | emc exp configs (detect, match, triangulate, fit); collect `min_frame 1` |
| `meta_fit_SMPLX_face.yml` | the lab's fitting stages with the 4 smooth losses removed (one time frame: their frame difference is NaN) |
| `meta_fit_SMPLX_face_v3.yml` | the same + the fix above, written by `make_meta_v3.py` |
| `fit_stages.py` | runs the fitting stages on saved triangulated keypoints (no detection needed) from 3 starts (default, A-pose, prior mean), keeps the lowest body-keypoint error: from the default T-pose start a raised arm could end bent the wrong way |
| `est_scale.py` | metres per camera unit from the triangulated limbs (SMPL-X mean limbs) |
| `kp2d_vitpose.py` | 2-D whole-body keypoints per view (ViTPose-L ONNX, box from the person mask) |
| `refine_fit.py` | after the fit: body (shape, pose, fingers) + a small correction per camera, against every view's 2-D keypoints and person mask; jaw kept from the fit |
| `check_fit.py` | per view: SMPL-X silhouette inside the person mask, IoU, 2-D keypoint error (body / hands / face), held-out views; sheet |
| `kp2d_hands_mp.py` | (experimental) MediaPipe hand keypoints on zoomed hand crops |
| `thuman_check.py` | THuman cases only: pose / shape vs a neutral refit of THuman's own SMPL-X |
| `e36_common.py`, `e36_losses.py` | shared helpers; `e36_losses.py` loads `myeasymocap/operations/prior_smplx.py` by file path |

## Run (per video)
```
emc --data config/datasets/mvimage.yml --exp config/idol_orbit/orbit_smplx_v3.yml --root <data> --out <out> --ranges 0 1 1 \
    --opt_exp args.at_final.fitting_each_person.skip True args.at_final.write.skip True ...   # triangulate only
python config/idol_orbit/fit_stages.py <out> config/idol_orbit/meta_fit_SMPLX_face_v3.yml smplx --inits default apose gmm
python config/idol_orbit/kp2d_vitpose.py <data>
python config/idol_orbit/refine_fit.py <data> <out> --src smplx --dst smplx_v3
python config/idol_orbit/check_fit.py <data> <out> --src smplx_v3
```

## Results (10 test videos, 2026-12-11)
- Fit with the fix vs the lab config: jaw sideways roll 0 in all 10 (was 7-33 deg); face points closer in 10 of 10; finger points
  closer in 10 of 10; body points closer in 7, equal 1, farther in 2.
- After the refinement, on views the fit never saw (every 4th view held out), median of 10: 2-D keypoint error body 13.7 -> 10.0 px,
  face 6.5 -> 6.1 px, share of the body inside the person mask 0.932 -> 0.966.
- Known limits: the body can only become slimmer than the mean shape (not heavier); mouths are fitted closed; fine finger gestures
  (e.g. a V sign) are not recovered: the hand keypoints come from a whole-body crop and the generated views disagree.
