<h1 align="center">GNM Live</h1>

**GNM Live** is a real-time monocular 3D head tracker built on Google's official [GNM Landmark Regressor (GLR)](https://huggingface.co/google/glr-v4) and [GNM Mesh Regressor (GMR)](https://huggingface.co/google/gmr-v4). It estimates head shape, pose and facial expressions from a single RGB video stream and returns a [GNM Head](https://huggingface.co/google/gnm-v4) mesh for each tracked frame.

[![GNM Live tracking head turns, a wink, a smile and tongue motion, with a mesh overlay on the left and a 3D view on the right](assets/gnm-live-demo.webp)](assets/gnm-live-demo.mp4)

<p align="center">
  Live camera overlay (left) and reconstructed mesh (right)
</p>


## Installation

Use Python 3.12 and an NVIDIA GPU with a compatible driver. Install CUDA Toolkit 12.8, CMake 3.24+ and Ninja, and make sure `nvcc`, `cmake` and `ninja` are on your `PATH`. The Windows build has been tested. The Linux instructions have not yet been verified end to end.

### 1. Create a virtual environment

From the repository root, follow the steps for your platform.

**Linux (Bash)** — Install GCC and G++ supported by CUDA 12.8 and the Python 3.12 `venv` module.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)** — Install Visual Studio C++ Build Tools with MSVC 14.44 and the Windows SDK.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies and build the CUDA modules

Run the remaining commands in the activated environment on either platform.

```shell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "huggingface_hub>=1.0" -e .
git clone https://github.com/LinzhouLi/GNM-Live.git
cd GNM-Live
gnm-live build
```

### 3. Download the models

One download from [Hugging Face](https://huggingface.co/LinzhouLi/GNM-Live/tree/main) supplies all eight runtime files (3.52 GB). It includes FaceBoxesV2, the original GNM head and texture, fitting data, and the converted GLR Large and GMR weights.

```shell
hf download LinzhouLi/GNM-Live --local-dir models
```

## Quick Start

### Live tracking

```shell
gnm-live --open
```

**USB webcam.** Select **USB**, choose your camera and click **Start tracking**.

**Phone camera.** Connect your phone and computer to the same Wi-Fi network. Install one of the following apps and grant camera and local network access when prompted.

- **Android** — Install [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam) from Google Play. Open **Video preferences**, choose the camera facing you, then return to the main screen and tap **Start server**.
- **iPhone or iPad** — Install [IP Camera Lite](https://apps.apple.com/us/app/ip-camera-lite/id1013455241) from the App Store. Tap **Turn on IP Camera Server**, disable **Multi-Cam** in **Settings** and select the camera facing you.

Keep the app open. In GNM Live, select **Phone**, enter the IP address and port shown in the app (e.g. `192.168.1.42:8080`), and click **Start tracking**.

> **Note:** If the video appears sideways or upside down, stop tracking, adjust **Rotation** in the web interface, and restart tracking. Do not rotate the video in the IP camera app.

If the preview stays blank, open `http://<ip>:<port>/video` in your computer's browser using the address shown on your phone. You should see live video.

### Video tracking

To preview a clip, run `gnm-live --video clip.mp4 --open` and click **Start tracking**. To export every frame, choose a new output directory and run the tracker from the command line.

```shell
gnm-live track --input clip.mp4 --output outputs/session
```

The export contains frame metadata (`frames.jsonl`), camera-space vertices and fitted parameters (`tracking.npz`), and mesh connectivity (`triangles.npy`). See the [export reader](examples/read_export.py).

### Python

```python
import cv2
from gnm_live import HeadTracker

frame = cv2.imread("frame.jpg")
with HeadTracker() as tracker:
    result = tracker.track(frame, timestamp=0.0)
    if result is not None:
        print(result.vertices.shape)  # torch.Size([17821, 3])
        print(result.pose.position_m.tolist())
```

For video, reuse one tracker and pass increasing timestamps in seconds. Results stay on the GPU. The tracker returns `None` when it cannot fit a face. See the [video example](examples/track_video.py) and [API reference](docs/interfaces.md).

## Method

GNM Live adapts the online tracking approach of [RealDenseFace](https://gapszju.github.io/RealDenseFace/) to Google's GNM head model. The tracker estimates pose and expression on every frame and refines the person's neutral head shape (identity) as new viewpoints become available.

1. **Detect and initialize.** FaceBoxesV2 locates the face. GLR Large predicts 729 landmarks and their uncertainties, and GMR provides an initial estimate of identity, pose and expression. The tracker fits the head to the landmarks and estimates the camera's focal length, which stays fixed for the rest of the track.

2. **Track pose and expression.** GLR updates the landmarks in a crop derived from the previous frame. The fit starts from the last accepted pose and, by default, a fresh GMR expression estimate. A CUDA Gauss–Newton solver minimizes the uncertainty-weighted landmark reprojection error together with temporal and anatomical constraints. Identity stays fixed during this step.

3. **Refine identity across keyframes.** The tracker selects up to nine keyframes with low landmark reprojection error and distinct head orientations. Each new keyframe must differ in head direction by at least 10° from every previous keyframe. Once there are at least two keyframes, the tracker jointly fits the landmarks across all keyframes, optimizing one shared set of identity parameters for head shape while allowing pose and expression to vary independently in each frame.

4. **Recover from tracking loss.** If landmark confidence falls below the threshold or the normalized reprojection error is too high, the tracker stops returning a mesh. It resumes detection and initializes a new track when a reliable face reappears.

## Documentation

- [Interfaces and file formats](docs/interfaces.md) covers the Python API, video exports and live recordings.
- [Model preparation](docs/models.md) lists the runtime files, explains optional conversion from Google checkpoints and describes how to rebuild for a different GPU.

## License

The original GNM-Live code is released under the [MIT License](LICENSE). Third-party code and model files retain their upstream terms.

- **Google GNM.** [GNM](https://github.com/google/gnm), the [head model](https://huggingface.co/google/gnm-v4) and the [GLR](https://huggingface.co/google/glr-v4) and [GMR](https://huggingface.co/google/gmr-v4) weights are distributed under Apache 2.0. 
- **FaceBoxesV2.** The [original repo](https://github.com/jhb86253817/FaceBoxesV2) is [MIT-licensed](third_party/FaceBoxesV2/LICENSE).
