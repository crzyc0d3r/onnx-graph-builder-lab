"""Run the whole pipeline: train (NumPy) -> build ONNX graph -> run with ONNX Runtime."""
import subprocess
import sys

for step in ("lab.train_numpy", "lab.build_onnx", "lab.run_onnxruntime"):
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, "-m", step], check=True)
