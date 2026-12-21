"""Single-stream captured operations shared by the frontend and solver."""

import torch


class Graph:
    """A graph owns its scratch and result tensors. Read before the next replay."""

    @torch.no_grad()
    def __init__(self, fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = fn()
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self):
        self.graph.replay()
        return self.result
