# Model preparation

Use the same working directory for every command or set `GNM_LIVE_HOME` to an absolute project directory first. For tracking, download the [runtime files](https://huggingface.co/LinzhouLi/GNM-Live) once with `hf download LinzhouLi/GNM-Live --local-dir models`. The conversion steps below are optional.

## 1. Optional conversion from Google checkpoints

Obtain the GNM Head v4.0, GLR head **large** v4.0 and GMR head v4.0 exports using the [GNM Prediction instructions](https://github.com/google/gnm/tree/main/gnm/prediction). The converter expects this input layout.

```text
checkpoints/
  gnm-v4/v4_0/gnm_head.npz
  glr-v4/v4_0/tflite/glr_head_large/metadata.json
  glr-v4/v4_0/tflite/glr_head_large/model.tflite
  gmr-v4/v4_0/tflite/gmr_head/model.tflite
```

Use a separate conversion environment with Python 3.12, the official `google-gnm` package with prediction dependencies and LiteRT. The tested versions are google-gnm 3.0.0 and ai-edge-litert 2.5.0. Run the following from the GNM Live checkout in that environment, substituting the source and checkpoint paths.

```powershell
python -m pip install -e "../gnm[predict-all]"
python -m pip install ai-edge-litert==2.5.0
python -m pip install --no-deps -e .
python -m gnm_live prepare-models --checkpoints ../gnm/checkpoints
```

The converter copies the GNM head, texture and GLR metadata unchanged, exports the fitting constraints and weights separately, and converts the two TFLite graphs to named NumPy arrays. The GLR signature is `serving_default`. The GMR signature is `inference_with_camera_to_image`. The graph layouts are tied to the SHA-256 values in [litert.py](../src/gnm_live/tools/litert.py). An unknown graph must be reviewed before extending the converter. The conversion environment is no longer needed during tracking.

## 2. Runtime files

The download includes the original [FaceBoxesV2](https://github.com/jhb86253817/FaceBoxesV2) checkpoint under the name `faceboxesv2.pth`. If you converted the Google models yourself, fetch the detector with `hf download LinzhouLi/GNM-Live faceboxesv2.pth --local-dir models`.

```text
models/
  gnm_head.npz                 # original head geometry, bases, vertex groups and UVs
  edgeflow_bw_4k.png           # original GNM texture
  gnm_fit_constraints.npz      # identity prior and anatomical contacts
  gnm_fit_weights.json         # default weights for each fitting term
  glr_head_large/
    model.npz                  # landmark regressor
    metadata.json              # landmark order and connectivity
  gmr_head/
    model.npz                  # mesh regressor
  faceboxesv2.pth              # face detector
build/native/                  # CUDA libraries installed by gnm-live build
```

Run `gnm-live doctor --smoke` to check the installation.

## 3. GPU portability

The CLI builds for the active GPU. For an explicit compute capability pass, for example, `gnm-live build --arch 89 --jobs 3`. Rebuild after changing toolchains or installing on a different architecture. If an existing CMake cache refers to an old source location, configure a fresh build directory. The Linux build, GPU smoke test and video export have been verified on Ubuntu 22.04 with GCC 11.4, CUDA Toolkit 12.8 and an RTX 4090.

The packaged cuBLASLt plans target an RTX 4090 with cuBLASLt 120803 and PyTorch 2.7.1+cu128. A device or library mismatch selects the same large networks with PyTorch mixed precision for both initial and subsequent frames. Run `gnm-live tune` on that machine to generate local plans under `.cache/`, then restart the process. Tuning uses synthetic inputs. Check latency and output accuracy on the target platform.

If `doctor` reports missing libraries, run `build` with CUDA Toolkit 12.8, a compatible host compiler and CMake on the path. A successful smoke check loads the assets and captures the CUDA graphs without opening a camera.
