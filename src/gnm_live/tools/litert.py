"""Extract the supported v4.0 exports into named, packed Torch state arrays.

Run with the LiteRT interpreter environment. No TensorFlow, torch or ONNX import
is needed here. Operator positions below describe two specific verified graphs.
a different export must be audited again instead of guessing its layouts.
"""

import hashlib
import mmap

import numpy as np
from ai_edge_litert import schema_py_generated as lite

MODELS = {
    "glr_large": (
        "glr-v4/v4_0/tflite/glr_head_large",
        "78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc",
        "serving_default",
    ),
    "gmr": (
        "gmr-v4/v4_0/tflite/gmr_head",
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
        "inference_with_camera_to_image",
    ),
}


class State:
    """Read constants from inline GLR buffers or file-relative GMR buffers."""

    def __init__(self, source, signature):
        self.source = source
        self.model = lite.Model.GetRootAsModel(source, 0)
        signatures = [self.model.SignatureDefs(i) for i in range(self.model.SignatureDefsLength())]
        selected = next(s for s in signatures if s.SignatureKey().decode() == signature)
        self.graph = self.model.Subgraphs(selected.SubgraphIndex())
        self.arrays = {}
        self.fcs = set()

    def op(self, index, kind):
        node = self.graph.Operators(index)
        opcode = self.model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()
        if opcode != getattr(lite.BuiltinOperator, kind):
            raise ValueError(f"Expected {kind} at {index}, got {opcode}")
        return node

    def constant(self, number):
        tensor = self.graph.Tensors(number)
        buf = self.model.Buffers(tensor.Buffer())
        if tensor.Type() != lite.TensorType.FLOAT32:
            raise ValueError(f"Expected float32 constant at {number}")
        if buf.DataLength():
            data = np.frombuffer(buf.DataAsNumpy(), dtype="<f4")
        else:
            data = np.frombuffer(self.source, "<f4", buf.Size() // 4, buf.Offset())
        return data.reshape(tuple(tensor.ShapeAsNumpy())).copy()

    def param(self, index, kind, slot=1):
        return self.constant(self.op(index, kind).Inputs(slot))

    def norm(self, name, add):
        self.arrays[name + ".weight"] = self.param(add - 2, "MUL").ravel()
        self.arrays[name + ".bias"] = self.param(add, "ADD").ravel()

    def linear(self, name, *indices):
        nodes = [self.op(i, "FULLY_CONNECTED") for i in indices]
        self.fcs.update(indices)
        for slot, suffix in ((1, ".weight"), (2, ".bias")):
            if nodes[0].Inputs(slot) < 0:
                continue
            arrays = [self.constant(n.Inputs(slot)) for n in nodes]
            self.arrays[name + suffix] = np.concatenate(arrays, axis=0)

    def mlp(self, name, first):
        self.norm(name + ".norm", first - 1)
        self.linear(name + ".up", first)
        self.linear(name + ".down", first + 2)

    def self_attention(self, name, first, output):
        # The TFLite graph orders the projections as K, V and pre-scaled Q.
        self.norm(name + ".norm", first - 1)
        self.linear(name + ".qkv", first + 4, first, first + 2)
        self.linear(name + ".out", output)

    def encoder(self, glr):
        conv = 1 if glr else 9
        self.arrays["encoder.patch.weight"] = self.param(conv, "CONV_2D").transpose(0, 3, 1, 2)
        self.arrays["encoder.patch.bias"] = self.param(conv, "CONV_2D", 2)
        self.arrays["encoder.position"] = self.param(conv + 1, "ADD").reshape(1, -1, 1024)
        self.arrays["encoder.prefix"] = self.param(conv + 3, "CONCATENATION", 0)
        stride = 52 if glr else 46
        for layer in range(24):
            first = conv + 17 + stride * layer
            output = first + stride - 32
            name = f"encoder.layers.{layer}"
            self.self_attention(name + ".attention", first, output)
            self.mlp(name + ".mlp", output + 15)
        self.norm("encoder.norm", conv + 16 + stride * 24)

    def fixed_query(self, name, first):
        self.norm(name + ".memory_norm", first - 1)
        self.linear(name + ".kv", first, first + 2)
        self.arrays[name + ".query"] = self.param(first + 6, "BATCH_MATMUL")[None]
        self.linear(name + ".out", first + 17)
        self.arrays[name + ".skip"] = self.param(first + 18, "ADD")
        self.mlp(name + ".mlp", first + 32)

    def glr(self):
        self.encoder(True)
        self.linear("adapt", 1266)
        self.fixed_query("summary", 1281)
        for layer, first in enumerate((1330, 1382)):
            self.self_attention(f"refine.{layer}.attention", first, first + 20)
            self.mlp(f"refine.{layer}.mlp", first + 35)
        self.fixed_query("landmarks", 1435)
        self.norm("heads.0.norm", 1483)
        self.linear("heads.0.xy", 1484)
        for layer in range(7):
            first = 1491 + layer * 60
            name = f"decoder.{layer}"
            self.norm(name + ".query_norm", first - 4)
            self.norm(name + ".memory_norm", first - 1)
            self.linear(name + ".kv", first, first + 2)
            self.linear(name + ".q", first + 4)
            self.linear(name + ".out", first + 20)
            self.mlp(name + ".mlp", first + 35)
            self.norm(f"heads.{layer + 1}.norm", first + 51)
            self.linear(f"heads.{layer + 1}.xy", first + 52)
        self.linear("log_variance", 1904)

    def gmr(self):
        self.encoder(False)
        self.arrays["frequencies"] = self.param(1158, "MUL")
        self.linear("camera_in", 1167)
        self.norm("camera_norm", 1180)
        self.linear("camera_out", 1182)
        # The first query is a sum of constant tensors folded by the exporter.
        variance = self.param(1185, "SUB", 0) - self.param(1185, "SUB")
        inv_std = 1.0 / np.sqrt(variance[..., None] + np.float32(1e-6))
        self.arrays["seed"] = inv_std * self.param(1189, "MUL") * self.param(
            1190, "MUL"
        ) + self.param(1191, "ADD")
        self.arrays["skip"] = self.param(1220, "ADD")
        self.norm("memory_norm", 1204)
        self.linear("kv", 1205, 1207)
        self.linear("q", 1209)
        self.linear("out", 1219)
        self.mlp("mlp", 1234)
        for layer in range(9):
            first = 1251 + layer * 78
            name = f"decoder.{layer}"
            self.self_attention(name + ".attention", first, first + 14)
            self.norm(name + ".query_norm", first + 28)
            self.norm(name + ".memory_norm", first + 31)
            self.linear(name + ".kv", first + 32, first + 34)
            self.linear(name + ".q", first + 36)
            self.linear(name + ".out", first + 46)
            self.mlp(name + ".mlp", first + 61)
        self.norm("norm", 1952)
        for key, index in zip(
            ("rotation", "translation", "identity", "expression"),
            (1958, 1960, 1961, 1962),
            strict=True,
        ):
            self.linear(key, index)

    def validate(self):
        count = sum(
            self.model.OperatorCodes(self.graph.Operators(i).OpcodeIndex()).BuiltinCode()
            == lite.BuiltinOperator.FULLY_CONNECTED
            for i in range(self.graph.OperatorsLength())
        )
        if len(self.fcs) != count:
            raise ValueError(f"Imported {len(self.fcs)} of {count} linear layers")
        if not all(np.isfinite(x).all() for x in self.arrays.values()):
            raise ValueError("Non-finite model parameters")


def extract(name, root, target):
    location, expected, signature = MODELS[name]
    with (root / location / "model.tflite").open("rb") as file:
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Unsupported TFLite file. Check the version and the signature.")
            state = State(data, signature)
            if name == "glr_large":
                state.glr()
            else:
                state.gmr()
            state.validate()
            print(name, len(state.fcs), "projections,", len(state.arrays), "state tensors")
            temp = target.with_suffix(".partial.npz")
            np.savez(temp, **state.arrays)
            temp.replace(target)
            print(target.resolve(), target.stat().st_size)
