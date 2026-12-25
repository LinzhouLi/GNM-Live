# Offline monocular fitting on VFHQ

Run from the GNM-Live checkout with the live tracker's environment and model files. Each clip is independent. The [fitter](../src/gnm_live/offline/monocular.py) uses only the image observations. Existing FLAME fits, including their field of view, play no role in initialization or optimization.

## Copy to local storage

On Linux, use a known SSH host with noninteractive authentication, Python 3 and GNU tar. Keep the remote tree stable during the copy.

```sh
python scripts/sync_vfhq.py --host source-host --source /data/VFHQ \
  --dest /local/VFHQ --state outputs/vfhq_copy
```

The [copy script](../scripts/sync_vfhq.py) streams one group at a time and includes all remaining root entries in a final batch. It compares each local file with the remote SHA-256 manifest before publishing it. It retries failed batches up to three times. Check `outputs/vfhq_copy/progress.json` for `status` and `bytes_verified`. The verified totals count only finished batches.

Repeat the same command after an interruption. Keep the state directory. Unchanged files in completed groups are recognized by size and timestamps. Partial groups are checked by hash and only missing or mismatched files are resent. An interrupted file starts over. Use a fresh state directory for a new source snapshot or a full checksum audit.

## Prepare and fit

After the copy reports `complete`, run the following commands in order. For a pilot, add the same `--limit 5` or `--manifest clips.csv` to both commands. The CSV needs a `relative_path` column with one full `groupNNN/Clip+...` path per row.

```sh
python scripts/prepare_vfhq.py --root /local/VFHQ --workers 8
python scripts/fit_monocular.py --root /local/VFHQ --gpus 2 --keyframes 32
```

[Preparation](../scripts/prepare_vfhq.py) keeps the numeric RGBA PNGs intact and writes `images/<id>.jpg` at quality 95 with 4:4:4 sampling, `masks/<id>.png` with the original soft alpha, and a `frames.json` index. It verifies the encoded mask pixel by pixel. A malformed frame keeps its ID and receives `invalid_source`. A clip with no usable RGBA frames or multiple resolutions fails preparation.

[Batch fitting](../scripts/fit_monocular.py) assigns clips dynamically to one persistent worker per listed GPU. It uses every indexed image. A gap other than five in the original frame IDs resets pose propagation. Failed detections, black frames and decode failures also break the track.

1. Select a well-supported detection and fit one frame using GMR, GLR, PnP and joint refinement of identity, motion and focal length. The pinhole camera has a centered principal point and equal focal lengths on both axes.
2. Track the full clip once with identity and focal length fixed.
3. Select up to 32 or 64 reliable keyframes by confidence, reprojection error and diversity of centered 3D landmarks. Jointly refine a shared identity and focal length with independent pose and expression per keyframe. Keep the initial calibration if fewer than two frames qualify or the update fails to improve the objective.
4. Track the full clip a second time with the resulting identity and focal length fixed. Initialize from first-pass motion and realign the pose when the focal length changes by more than 10%.

## Outputs and resume

Each clip stores `tracking_results.npz`, up to three JPEG comparisons with 80% mesh opacity and a final `summary.json` under `GNM_tracking/v1/`. No per-frame meshes are stored. Use `--output outputs/pilot` to write results to `outputs/pilot/<group>/<clip>/` instead. Repeat the same command to skip matching complete clips and restart unfinished clips.

The arrays follow the [multiview format](multiview.md#reading-results) with one view. Filter by `frame_reliable` before consuming `dynamic`, `bbox` or `landmarks_q`. Use `frame_ids` to locate images and masks, and inspect `view_status` for rejected frames. The file also includes the final intrinsic matrix `K`, `glr_weights` in accepted-pair order, `initial_frame_id`, `initial_focal_px`, `focal_px`, `calibration_status`, `first_pass_reliable` and `first_pass_error_px`. Limited head motion can leave monocular focal length poorly constrained even when the pixel error is small.
