"""Build the ONNX computation graph for the trained MLP by hand.

This is the step a framework exporter (torch.onnx.export, tf2onnx, skl2onnx)
does for you. Doing it manually shows what an ONNX file really is: a protobuf
holding a graph of standardized operators (Gemm, Relu, Softmax, ArgMax), the
tensor shapes flowing between them, the weights as initializers, and metadata.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
OPSET = 17


def build_graph(params: dict) -> onnx.ModelProto:
    n_in = params["W1"].shape[0]
    n_out = params["W2"].shape[1]

    # Inputs and outputs. "N" is a symbolic batch dimension: any batch size works.
    x = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["N", n_in])
    probs = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["N", n_out])
    label = helper.make_tensor_value_info("label", TensorProto.INT64, ["N"])

    # Weights are baked into the file as initializers.
    inits = [numpy_helper.from_array(params[k], name=k) for k in ("W1", "b1", "W2", "b2")]

    nodes = [
        helper.make_node("Gemm", ["pixels", "W1", "b1"], ["pre1"], name="fc1"),
        helper.make_node("Relu", ["pre1"], ["h1"], name="relu1"),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["logits"], name="fc2"),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1, name="softmax"),
        helper.make_node("ArgMax", ["logits"], ["label"], axis=1, keepdims=0, name="argmax"),
    ]

    graph = helper.make_graph(nodes, "digits_mlp", [x], [probs, label], initializer=inits)
    model = helper.make_model(
        graph,
        producer_name="onnx-graph-builder-lab",
        opset_imports=[helper.make_opsetid("", OPSET)],
    )
    model.doc_string = "Two-layer MLP for 8x8 digit classification, built by hand."
    model.ir_version = 8  # keep the file readable by slightly older runtimes
    onnx.checker.check_model(model)
    return model


def describe(model: onnx.ModelProto) -> None:
    g = model.graph
    print(f"graph '{g.name}'  opset {model.opset_import[0].version}  ir {model.ir_version}")
    print("inputs :", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])
    print("outputs:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.output])
    print("initializers:", [(t.name, list(t.dims)) for t in g.initializer])
    print("nodes  :")
    for n in g.node:
        print(f"   {n.name:8s} {n.op_type:8s} {list(n.input)} -> {list(n.output)}")


def main() -> None:
    params = dict(np.load(ARTIFACTS / "mlp_weights.npz"))
    model = build_graph(params)
    out = ARTIFACTS / "digits_mlp.onnx"
    onnx.save(model, out)
    describe(model)
    print(f"saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
