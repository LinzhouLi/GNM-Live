"""Check runtime prerequisites. No camera, downloads or implicit model conversions."""

from gnm_live.layout import ASSETS, HOME, LIB, MODEL, MODEL_DOWNLOAD

KERNELS = (
    "geometry",
    "contacts",
    "contact_jacobian",
    "rasterize",
    "roi",
    "attention",
    "vit_lt",
    "observations",
    "loop",
    "assembly",
    "cost",
)


def check_runtime(smoke: bool = False) -> int:
    """Report all missing assets and shared libraries in a single pass."""
    print(f"Working directory  {HOME}")
    missing = [name for name in ASSETS if not (MODEL / name).is_file()]
    if missing:
        print("Missing model files", ", ".join(missing))
        print(MODEL_DOWNLOAD)
    bad = bool(missing)
    try:
        import cv2
        import torch

        from gnm_live.cuda.bindings import library
    except ImportError as exc:
        print("Missing runtime dependency", exc)
        return 1
    print(f"PyTorch {torch.__version__}   CUDA {torch.version.cuda}   OpenCV {cv2.__version__}")
    if not torch.cuda.is_available():
        print("A CUDA-capable PyTorch installation and an NVIDIA GPU are required.")
        return 1
    print(torch.cuda.get_device_name(), "SM", torch.cuda.get_device_capability())
    for name in KERNELS:
        try:
            module = library(name)
            if name == "rasterize" and not hasattr(module, "mesh_textured"):
                print("Outdated mesh renderer. Run gnm-live build before recording.")
                bad = True
        except OSError as exc:
            print(f"Could not load {name} under {LIB}", exc)
            bad = True
    if bad:
        return 1
    print(f"Found {len(ASSETS)} assets. Loaded {len(KERNELS)} native modules.")
    if smoke:
        from gnm_live.pipeline import Pipeline
        from gnm_live.runtime import configure

        configure()
        pipe = Pipeline(640, 480)
        print("Captured solver and inference graphs.", pipe.frontend.precision)
    return 0
