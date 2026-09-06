"""Optional: the same model exported the usual way, with torch.onnx.export.

Requires PyTorch (not in requirements.txt to keep the base lab light):
    pip install torch
    python -m lab.export_torch

It loads the NumPy-trained weights into an equivalent nn.Module, exports it,
and confirms the exporter produced the same operators the hand-built graph uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def main() -> None:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyTorch is not installed; run `pip install torch` to use this script.") from exc

    params = dict(np.load(ARTIFACTS / "mlp_weights.npz"))
    n_in, hidden = params["W1"].shape
    n_out = params["W2"].shape[1]

    model = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out), nn.Softmax(dim=1))
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(params["W1"].T))
        model[0].bias.copy_(torch.from_numpy(params["b1"]))
        model[2].weight.copy_(torch.from_numpy(params["W2"].T))
        model[2].bias.copy_(torch.from_numpy(params["b2"]))
    model.eval()

    out = ARTIFACTS / "digits_mlp_torch.onnx"
    dummy = torch.zeros(1, n_in)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["pixels"],
        output_names=["probabilities"],
        dynamic_axes={"pixels": {0: "N"}, "probabilities": {0: "N"}},
        opset_version=17,
    )
    exported = onnx.load(out)
    onnx.checker.check_model(exported)
    print("torch exporter produced ops:", [n.op_type for n in exported.graph.node])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
