"""Train a two-layer MLP on the 8x8 digits dataset using only NumPy.

The framework-free trainer keeps the focus on the export step: whatever produced
the weights, the deployable artifact is the ONNX graph built in build_onnx.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def load_data(seed: int = 0):
    digits = load_digits()
    x = (digits.data / 16.0).astype(np.float32)  # pixels in [0, 1]
    y = digits.target.astype(np.int64)
    return train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)


def forward(params: dict, x: np.ndarray) -> np.ndarray:
    """Logits = relu(x @ W1 + b1) @ W2 + b2. Mirrors the ONNX graph exactly."""
    h = np.maximum(x @ params["W1"] + params["b1"], 0.0)
    return h @ params["W2"] + params["b2"]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(x, y, hidden: int = 64, epochs: int = 30, lr: float = 0.5, batch: int = 64, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_in, n_out = x.shape[1], int(y.max()) + 1
    params = {
        "W1": (rng.standard_normal((n_in, hidden)) * np.sqrt(2.0 / n_in)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "W2": (rng.standard_normal((hidden, n_out)) * np.sqrt(2.0 / hidden)).astype(np.float32),
        "b2": np.zeros(n_out, dtype=np.float32),
    }
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            xb, yb = x[idx], y[idx]
            # forward
            pre = xb @ params["W1"] + params["b1"]
            h = np.maximum(pre, 0.0)
            probs = softmax(h @ params["W2"] + params["b2"])
            # backward (cross-entropy)
            d_logits = probs
            d_logits[np.arange(len(yb)), yb] -= 1.0
            d_logits /= len(yb)
            gW2 = h.T @ d_logits
            gb2 = d_logits.sum(0)
            dh = (d_logits @ params["W2"].T) * (pre > 0)
            gW1 = xb.T @ dh
            gb1 = dh.sum(0)
            for k, g in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2)):
                params[k] -= (lr * g).astype(np.float32)
        if (epoch + 1) % 10 == 0:
            acc = (forward(params, x).argmax(1) == y).mean()
            print(f"epoch {epoch + 1:3d}  train acc {acc:.3f}")
    return params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()

    x_tr, x_te, y_tr, y_te = load_data()
    params = train(x_tr, y_tr, hidden=args.hidden, epochs=args.epochs)
    test_acc = (forward(params, x_te).argmax(1) == y_te).mean()
    print(f"test acc {test_acc:.3f}")

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez(ARTIFACTS / "mlp_weights.npz", **params)
    np.savez(ARTIFACTS / "test_split.npz", x=x_te, y=y_te)
    print(f"saved weights and test split to {ARTIFACTS}")


if __name__ == "__main__":
    main()
