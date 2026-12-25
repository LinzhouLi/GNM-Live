# Offline multiview fitting

Run from the GNM-Live checkout with the same Python environment, CUDA build and model files as the live tracker. Dataset-specific code lives under [scripts](../scripts/fit_multiview.py). The reusable [fitter](../src/gnm_live/offline/multiview.py) operates on calibrated landmark observations.

## Quick start

Process one sequence on one GPU or a bounded batch on four GPUs.

```sh
python scripts/fit_multiview.py --dataset nersemble --root /data/nersemble \
  --subject 387 --sequence FREE --gpus 0 --keyframes 32

python scripts/fit_multiview.py --dataset ava256 --root /data/ava256 \
  --limit 12 --gpus 0 1 2 3 --keyframes 64 --output outputs/ava64
```

By default, each subject stores results under `GNM_tracking/v1/<sequence>/`, alongside `sequences/` on NeRSemble or `decoder/` on Ava256. This also applies to mixed CSV batches.

- NeRSemble uses `/data/nersemble/387/GNM_tracking/v1/FREE/`.
- Ava256 uses `/data/ava256/<subject>/GNM_tracking/v1/EXP_head001/`.

For benchmarks or other fitting settings, pass `--output <dir>` to write to `<dir>/<dataset>/<subject>/<sequence>/`.

To test decoding and fitting on a local sequence, set `GNM_LIVE_TEST_NERSEMBLE` to a directory such as `/data/nersemble/387/sequences/FREE` and run `python -m unittest discover -s tests -p test_multiview.py`. The test samples up to 12 time points and keeps the results in memory.

With `--dataset`, the root contains subject folders. Use `--subject` to process one person and `--sequence` to restrict that person to one sequence. Omitting these filters and `--limit` selects the entire dataset. `--start` and `--stride` operate on zero-based rows within each sequence. `--frames` caps the number of selected time points. Sampling starts at row 0 and runs to the end by default.

The default stride is **5 for NeRSemble** (14.6 FPS from 73 FPS) and **1 for Ava256** (every published frame). These defaults apply per sequence, including mixed manifests. An explicit `--stride` overrides both datasets. To reproduce earlier full-rate NeRSemble runs, use `--stride 1`. Resume checks use the resolved stride. Original frame IDs stay unchanged.

For a mixed batch, supply a CSV and the parent of both dataset directories. Keep leading zeros in IDs. For example, replace the Ava256 placeholder with an actual subject folder name.

```csv
dataset,subject,sequence
nersemble,017,FREE
ava256,AVATAR_SUBJECT,EXP_head001
```

```sh
python scripts/fit_multiview.py --manifest jobs.csv --root /data \
  --gpus 0 1 2 3 --decode-threads 3
```

Each GPU process loads the frontend, head and renderer once. It claims another sequence whenever it finishes. CPU threads decode several cameras into a bounded queue. Each decoder owns its video or ZIP handle. Changing image resolution rebinds the frontend graphs. Each sequence starts with fresh tracking state.

**Resume** by repeating the same command. Each sequence writes to a temporary directory and publishes `summary.json` last. The scheduler skips matching outputs with all recorded files present at their expected sizes. Incomplete sequences restart from the beginning. Use a different output directory for different fitting settings. The default is one retry per failed sequence. The command exits nonzero if failures remain. Use a single scheduler for a given output tree.

## Pipeline

1. **Read and align views.** NeRSemble uses `sequences/<sequence>/images/cam_<id>_s.mp4`, zero-based frame indices and `calibration/camera_params.json`. Scale the intrinsics from 2200 × 3208. Check the per-camera `frame_jump_validation.npz` mask when available and compare immediate video neighbors for isolated cuts. Ava256 uses the raw decoder layout, original `seg_id` and `frame_id` from `frame_list.csv`, `camera_calibration.json`, `head_pose/head_pose.zip` and `image/cam<ID>.zip`. OpenCV must support AVIF. Transpose K and T, quarter-scale K for 667 × 1024, convert millimetres to metres, and apply the display color transform once. Both loaders assume a pinhole projection with no further lens correction.
2. **Select and filter observations.** Use up to `--max-views` (16) from the optional `--cameras` list or all indexed cameras. Ava256 updates the selection from the head pose, excludes rear and steep angles, and spreads views around a frontal anchor. Reject near-black frames, failed face detections, GLR confidence below 0.5, and crops with less than 75% of either dimension visible. Each image gets a fresh detection. A camera needs epipolar agreement within 10 pixels with at least half of its peers. GMR runs when a camera becomes the best seed candidate. If epipolar filtering rejects the winner, reacquire from the best remaining view.
3. **Fit one world-space pose and expression per time point.** Initialize identity from the median of the frame seeds. Align pose by PnP. With all camera parameters fixed, minimize uncertainty-weighted landmark reprojection and anatomical penalties across accepted views. Remove views with mean error at or above 4.5% of the landmark box diagonal and refit. The previous action initializes the next frame. Failed solves retry from PnP. Below `--min-views` (3), keep the frame ID, mark it unreliable and reset pose initialization.
4. **Refine one identity per sequence.** Select up to 32 keyframes by default, or 64 with `--keyframes 64`. Use all reliable frames if fewer are available. Start from the frame with the most views and use farthest-point sampling on centered 3D landmarks. Assemble Jacobians in blocks of eight frames. A single Schur solve and a single LM acceptance test cover all selected frames, with one shared identity prior and independent per-frame actions.
5. **Refit and export.** Fix the refined identity and refit the sequence from the first-pass actions. Project the resulting 729 landmarks into every indexed camera. Render full meshes only for the sampled JPEGs. Identity estimates are independent across sequences.

## Reading results

Each sequence directory contains `tracking_results.npz`, `summary.json` with timing and rejection counts, and up to `--previews` (3) JPEG sheets sampled over reliable frames. Each sheet shows three original views on top and the fitted meshes at 80% opacity over those views below. T is the number of selected time points, V is the number of indexed cameras, and N is the number of accepted frame-camera pairs.

| Field | Shape | Meaning |
| --- | --- | --- |
| `frame_ids`, `camera_ids` | T and V | Original IDs in array order |
| `cameras` | V × 16 | World-to-camera R in row-major order, translation in metres, fx, fy, cx, cy in pixels |
| `identity`, `dynamic` | 253 and T × 398 | Shared identity and per-frame 383 expressions, four joint rotation vectors in radians, root translation in metres |
| `landmarks_q` | T × V × 729 × 2 | Fitted GNM projections in original image coordinates, including cameras excluded from the fit |
| `bbox` | T × V × 4 | Unclipped projected head bounds excluding neck points, in pixel xyxy order |
| `projection_valid` | T × V | Projection exists with positive depth. This does not test occlusion or visibility |
| `glr_q`, `glr_bbox` | N × 729 × 2 and T × V × 4 | Sparse GLR measurements in mask order and observed GLR crop boxes in pixel xyxy order |
| `landmark_vertex_ids` | 729 | GNM vertex indices in GLR order |
| `frame_reliable`, `restarted` | T each | Fit passed checks, PnP attempted in either pass |
| `frame_view_mask`, `view_status` | T × V each | Accepted observations and per-view exclusion reason |
| `confidence`, `error_px` | T × V each | GLR confidence and mean valid-landmark reprojection error in accepted views |
| `keyframe_ids`, `identity_cost` | K and 2 | Original keyframe IDs and joint cost before and after optimization |

Both coordinate arrays ending in `_q` use signed int16 at 16 units per pixel. Missing points and points beyond the signed storage range (about ±2048 pixels) use -32768 for both coordinates. Decode before training. Missing actions, boxes and unused errors are NaN. Use the reliability and observation masks for training. A projected point can lie outside the image, behind the face, or in an unobserved camera.

```python
import numpy as np
from scripts.offline.export import decode_xy

with np.load("/data/nersemble/387/GNM_tracking/v1/FREE/tracking_results.npz") as fit:
    t, v = np.nonzero(fit["frame_view_mask"])
    xy = decode_xy(fit["landmarks_q"][t[0], v[0]])
    observed = decode_xy(fit["glr_q"][0])  # same pair
    box = fit["bbox"][t[0], v[0]]
    expression = fit["dynamic"][t[0], :383]
```
