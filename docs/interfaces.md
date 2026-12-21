# Interfaces and file formats

## Python

`HeadTracker(TrackerConfig(...))` owns the runtime. `prepare(width, height)` is optional and moves model load and graph capture ahead of the first call. Preparing an existing tracker starts a new trajectory. `track(bgr, timestamp)` accepts an H × W × 3 uint8 OpenCV image and a strictly increasing timestamp in seconds. Omit the timestamp to use the local performance clock. `None` means no accepted fit. Call `reset()` before seeking or switching subjects. Use a context manager or call `close()` when done.

Use one thread and CUDA stream. Initialization sets OpenCV to one thread and PyTorch to two CPU threads, and disables TF32 for CUDA matmul and cuDNN. These are process-wide settings. Transfer output tensors explicitly with `.cpu().numpy()` for NumPy clients. Reading a scalar on the CPU can synchronize the device.

| Result | Shape or meaning |
| --- | --- |
| `index`, `timestamp` | Accepted frame index since calibration and input time |
| `vertices`, `tracker.triangles` | 17,821 × 3 camera-space positions in metres and full triangle indices |
| `identity`, `expression` | 253 and 383 coefficients |
| `pose.position_m` | Head joint in metres |
| `pose.root_rotation`, `pose.joint_rotvecs`, `pose.root_translation_m` | 3 × 3 root rotation, 4 × 3 local axis angles, 3 root offsets |
| `camera.values`, `camera.fov_y_deg` | Pixel intrinsics [fx, fy, cx, cy] and vertical angle in degrees |
| `landmarks`, `observations`, `projected` | 729 × 2 unfiltered valid GLR positions, filtered fit input and fitted projections |
| `weights` | 729 fitting weights. Zero denotes ignored observations |
| `tracking_box`, `glr_crop` | [left, top, right, bottom] in input pixels, potentially outside the frame |
| `identity_version`, `keyframes` | Version used for the current mesh and admitted fit indices |
| `is_keyframe`, `identity_updated`, `error_px` | Admission, pending identity publication and mean valid reprojection error |

Use `tracker.set_controls(smoothing=0.9, smooth_other=0.3)` between calls. The complete list and limits live in [tracking/tuning.py](../src/gnm_live/tracking/tuning.py). A change updates device buffers in place. An identity weight change takes effect when the next identity problem is solved. Use a reset to apply new weights to registration.

## Ordered video export

`gnm-live track --input clip.mp4 --output outputs/take` creates a new directory.

- `frames.jsonl` contains one line per input, including missing fits. The `frame` key is the source index. `fit_index` restarts at each calibration.
- `tracking.npz` holds per-fit arrays under a zero-padded source index, such as `000042/vertices`. Read with `numpy.load(..., allow_pickle=False)`. Only accepted frames have arrays.
- `triangles.npy` holds the complete topology once.

The CLI uses frame index divided by the nominal video rate. Variable presentation timestamps are not recovered. For measured timestamps use the Python API. An uncompressed mesh alone costs about 209 KiB per frame.

## Live session recording

Press **Record** during tracking. Each take gets a new `recordings/<date>-<time>-<id>/` directory. The GUI reports the absolute path and count after the writer finishes.

| File | Contents |
| --- | --- |
| `input.avi` | Processed input image before the browser applies display mirroring or annotations |
| `result.avi` | CUDA-rendered overlay in input camera coordinates |
| `frames.jsonl` | Capture number, timestamps, state, intrinsics, metrics, parameters and optional sample key |
| `samples.npz` | One structured array per tracked, recorded frame using the [recording schema](../src/gnm_live/io/recording.py) |

The input has the selected orientation and a maximum long side of 1,280 pixels. AVI uses MJPEG and a constant frame rate, with odd dimensions padded to even sizes. Use `captureTime` for actual timing. The result video does not include browser orbit, wireframe, boxes or control panels. On a frame without a fit, the result repeats the input and the sample key is null. In first-only mode the absent GMR fields are NaN after registration.

The bounded writer skips the entire input, output and state tuple under sustained disk pressure. The live reader can also replace stale camera frames. The workbench distinguishes the two counters. Keyframe thumbnails are session-local. Treat recordings as sensitive biometric data.
