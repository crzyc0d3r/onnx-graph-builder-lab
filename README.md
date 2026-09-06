# ONNX Graph Builder Lab

Train a small classifier with nothing but NumPy, **build its ONNX computation
graph by hand**, and run that graph with [ONNX Runtime](https://github.com/microsoft/onnxruntime).
The point is to see exactly what a framework exporter produces and what the
runtime does with it, instead of treating `export()` as a black box.

## Why

Models get trained in one framework and served somewhere else: a C++ service,
a phone, a GPU runtime, a CPU-only container. [ONNX](https://github.com/onnx/onnx)
is the neutral format in between. An `.onnx` file is a protobuf holding

- a graph of **standardized operators** (`Gemm`, `Relu`, `Softmax`, `ArgMax`, ...),
- the **tensor shapes** that flow between them (with symbolic dims such as `N` for batch),
- the **weights** baked in as initializers,
- **metadata** (opset version, producer, doc string).

ONNX Runtime then loads that graph, rewrites it (operator fusion, constant
folding), partitions it across the available Execution Providers (CPU, CUDA,
CoreML, ...) and executes it. This lab makes each of those pieces visible:

- `build_onnx.py` prints the graph it constructed node by node.
- `run_onnxruntime.py` saves ORT's optimized copy of the graph and shows the
  rewrite (`Gemm + Relu` becomes a single `FusedGemm` on CPU).
- Parity between the NumPy forward pass and ORT is asserted (max abs diff ~1e-7),
  which is the validation step you still owe before shipping any exported model.
- A latency table compares NumPy and ORT across batch sizes and reports which
  Execution Provider ran the model.

## Code map

| File | Responsibility |
|------|----------------|
| `lab/train_numpy.py` | Loads the 8x8 digits dataset (bundled with scikit-learn, no download), trains a 2-layer MLP with hand-written backprop, saves `artifacts/mlp_weights.npz` and the test split. `forward()` is the reference implementation the ONNX graph must reproduce. |
| `lab/build_onnx.py` | Constructs the ONNX model with `onnx.helper`: inputs/outputs with a symbolic batch dim, initializers for the weights, five operator nodes, opset 17. Runs `onnx.checker` and prints a description of the graph. |
| `lab/run_onnxruntime.py` | Creates an `InferenceSession` (preferring CUDA/CoreML when available), checks parity with NumPy, dumps the ORT-optimized graph, benchmarks NumPy vs ORT at batch 1/16/256. |
| `lab/export_torch.py` | Optional: loads the same weights into an `nn.Sequential` and exports with `torch.onnx.export`, so you can compare the exporter's output to the hand-built graph. Needs `pip install torch`. |
| `run_all.py` | Runs train, build, and run in sequence. |

```mermaid
flowchart LR
    D[(digits dataset)] --> T[train_numpy.py<br/>NumPy MLP + backprop]
    T -->|mlp_weights.npz| B[build_onnx.py<br/>onnx.helper graph]
    T -->|mlp_weights.npz| X[export_torch.py<br/>torch.onnx.export, optional]
    B -->|digits_mlp.onnx| R[run_onnxruntime.py]
    R --> P[parity vs NumPy]
    R --> O[optimized graph dump]
    R --> L[latency by batch size]
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
# or step by step
python -m lab.train_numpy --epochs 30
python -m lab.build_onnx
python -m lab.run_onnxruntime
# optional, needs torch
pip install torch && python -m lab.export_torch
```

Sample output:

```
test acc 0.975
nodes  :
   fc1      Gemm     ['pixels', 'W1', 'b1'] -> ['pre1']
   relu1    Relu     ['pre1'] -> ['h1']
   fc2      Gemm     ['h1', 'W2', 'b2'] -> ['logits']
   softmax  Softmax  ['logits'] -> ['probabilities']
   argmax   ArgMax   ['logits'] -> ['label']
parity: max |numpy - ort| = 2.38e-07, label agreement 1.000, ORT test acc 0.975
graph after ORT optimization: ['FusedGemm', 'Gemm', 'ArgMax', 'Softmax']
 batch      numpy        ort
     1        5.2       14.9
    16       19.0        6.7
   256      462.0       45.6
```

## Things to try

- Change `OPSET` in `build_onnx.py` and see which operator versions the checker accepts.
- Set `optimize=False` in `make_session` to run the raw graph and compare latency.
- Install `onnxruntime-gpu` (or a CoreML-enabled build) and watch `session providers` change without touching the model file.
- Add a `Conv` layer to the NumPy model and extend the graph builder; the parity check will tell you immediately if the hand-built graph drifts from the reference.

## Caveats worth remembering

Not every framework op has an ONNX equivalent, Execution Provider coverage
varies by hardware, graph partitioning is heuristic, session start-up grows with
model size, and mixed precision can shift numerics slightly. ONNX removes the
custom glue between training and serving; it does not remove the need to
validate the exported model, which is what the parity check here stands in for.
