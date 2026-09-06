"""Load the hand-built ONNX file with ONNX Runtime, validate it, benchmark it.

Three things are checked:
1. Parity: ORT's probabilities/labels match the NumPy forward pass.
2. Graph optimization: what ORT rewrites the graph into before executing.
3. Latency: NumPy vs ORT at several batch sizes, with the Execution Provider used.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from .train_numpy import forward, softmax

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def make_session(path: Path, optimize: bool = True, save_optimized: Path | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    if save_optimized is not None:
        opts.optimized_model_filepath = str(save_optimized)
    # Providers are tried in order; CUDA/CoreML/etc. are used when the wheel supports them.
    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    providers = [p for p in preferred if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


def check_parity(sess: ort.InferenceSession, params: dict, x: np.ndarray, y: np.ndarray) -> None:
    ref_probs = softmax(forward(params, x))
    ort_probs, ort_label = sess.run(None, {"pixels": x})
    max_abs = float(np.abs(ref_probs - ort_probs).max())
    agree = float((ref_probs.argmax(1) == ort_label).mean())
    acc = float((ort_label == y).mean())
    print(f"parity: max |numpy - ort| = {max_abs:.2e}, label agreement {agree:.3f}, ORT test acc {acc:.3f}")
    assert max_abs < 1e-4 and agree == 1.0, "ONNX graph does not reproduce the NumPy model"


def bench(fn, x: np.ndarray, repeats: int = 200) -> float:
    fn(x)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(x)
    return (time.perf_counter() - t0) / repeats * 1e6  # microseconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ARTIFACTS / "digits_mlp.onnx")
    args = ap.parse_args()

    params = dict(np.load(ARTIFACTS / "mlp_weights.npz"))
    split = np.load(ARTIFACTS / "test_split.npz")
    x, y = split["x"], split["y"]

    print("available execution providers:", ort.get_available_providers())
    optimized_path = ARTIFACTS / "digits_mlp.optimized.onnx"
    sess = make_session(args.model, optimize=True, save_optimized=optimized_path)
    print("session providers:", sess.get_providers())

    check_parity(sess, params, x, y)

    opt = onnx.load(optimized_path)
    print("graph after ORT optimization:", [n.op_type for n in opt.graph.node])

    print("\nlatency per call (microseconds, lower is better)")
    print(f"{'batch':>6} {'numpy':>10} {'ort':>10}")
    for batch in (1, 16, 256):
        xb = np.ascontiguousarray(x[:batch] if batch <= len(x) else np.tile(x, (batch // len(x) + 1, 1))[:batch])
        t_np = bench(lambda a: softmax(forward(params, a)), xb)
        t_ort = bench(lambda a: sess.run(None, {"pixels": a}), xb)
        print(f"{batch:>6} {t_np:>10.1f} {t_ort:>10.1f}")


if __name__ == "__main__":
    main()
