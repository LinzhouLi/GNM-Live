"""Choose cuBLASLt algorithms from synthetic data, ignoring all video content."""

import torch

from gnm_live.inference.cublas_lt import Engine, enable
from gnm_live.inference.weights import load_model
from gnm_live.pipeline import configure


@torch.no_grad()
def tune_all():
    """Use synthetic images to tune both networks for the active CUDA platform."""
    configure()
    torch.manual_seed(2026)
    for name in ("glr_large", "gmr"):
        tune(name)


def tune(name):
    net = load_model(name, accelerated=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        side = 448 if name == "glr_large" else 252
        inputs = [torch.randint(0, 256, (1, side, side, 3), dtype=torch.uint8, device="cuda")]
        if name == "gmr":
            inputs.append(
                torch.tensor(
                    [[[480.0, 0.0, 126.0], [0.0, 480.0, 126.0], [0.0, 0.0, 1.0]]],
                    device="cuda",
                )
            )
        target = net(*inputs)
        for half in (False, True):
            engine = Engine(network=name, calibrate=True, half_math=half)
            enable(net, engine)
            outputs = net(*inputs)
            for i, (output, reference) in enumerate(zip(outputs, target, strict=True)):
                if not output.isfinite().all():
                    raise ValueError("Nonfinite tuned output")
                print(
                    "output",
                    i,
                    "mean absolute delta",
                    float((output - reference).abs().mean()),
                )
            engine.save()
