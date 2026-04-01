"""
PYTORCH FOR ML - Part 1: Tensors and Shapes
=============================================
PyTorch's core data structure is a TENSOR — exactly like NumPy arrays,
but with two superpowers:
  1. Can run on GPU (much faster for large models)
  2. Tracks operations automatically for gradient computation (autograd)

In ML:
  - A data point      → 1D tensor  e.g. [age, salary, score]
  - A dataset         → 2D tensor  e.g. (100 samples × 3 features)
  - A batch of images → 3D/4D tensor e.g. (32 images × 3 channels × 28 × 28)

Run this file:  python 01_tensors_and_shapes.py
"""

import torch
import numpy as np

print(f"PyTorch version: {torch.__version__}")
print(f"GPU available  : {torch.cuda.is_available()}")
print()

# ──────────────────────────────────────────────
# 1. Creating Tensors
# ──────────────────────────────────────────────

# From a Python list (like np.array)
sample = torch.tensor([25.0, 50000.0, 8.5])
print("One data point:", sample)
print("Shape:", sample.shape)       # torch.Size([3])
print("Dtype:", sample.dtype)       # torch.float32
print()

# A small dataset: 4 students × 3 exam scores
dataset = torch.tensor([
    [85.0, 90.0, 78.0],   # student 1
    [70.0, 65.0, 80.0],   # student 2
    [92.0, 88.0, 95.0],   # student 3
    [60.0, 72.0, 68.0],   # student 4
])
print("Dataset (4 students, 3 exams):\n", dataset)
print("Shape:", dataset.shape)          # torch.Size([4, 3])
print("Rows (samples)    :", dataset.shape[0])   # 4
print("Cols (features)   :", dataset.shape[1])   # 3
print()

# ──────────────────────────────────────────────
# 2. Common factory functions (mirror of NumPy)
# ──────────────────────────────────────────────

print("zeros (3,4):\n", torch.zeros(3, 4))
print()
print("ones (2,3):\n",  torch.ones(2, 3))
print()
print("eye (3x3):\n",   torch.eye(3))          # identity matrix
print()
print("arange 0→10 step 2:", torch.arange(0, 10, 2))
print("linspace 0→1 (5pts):", torch.linspace(0, 1, 5))
print()

# Random tensors — used to initialize neural network weights
torch.manual_seed(42)                          # reproducible results
print("random uniform (3,3):\n",  torch.rand(3, 3).round(decimals=3))
print("random normal  (3,3):\n",  torch.randn(3, 3).round(decimals=3))
print("random integers (3,3):\n", torch.randint(0, 10, (3, 3)))
print()

# ──────────────────────────────────────────────
# 3. Tensor properties — always check these
# ──────────────────────────────────────────────

t = torch.randn(4, 5)
print("Tensor t:\n", t.round(decimals=3))
print("  shape   :", t.shape)       # torch.Size([4, 5])
print("  ndim    :", t.ndim)        # 2
print("  dtype   :", t.dtype)       # torch.float32
print("  device  :", t.device)      # cpu  (or cuda:0 if on GPU)
print("  numel() :", t.numel())     # 20 — total number of elements
print()

# ──────────────────────────────────────────────
# 4. Data types — why they matter in ML
# ──────────────────────────────────────────────
# Neural networks train in float32 (default in PyTorch)
# Labels for classification must be int64 (Long)

features = torch.tensor([1.5, 2.3, 0.8])       # float32 by default
labels   = torch.tensor([0, 1, 2])              # int64  by default

print("Features dtype:", features.dtype)   # torch.float32
print("Labels   dtype:", labels.dtype)     # torch.int64

# Cast between types
as_float = labels.float()            # int64 → float32
as_int   = features.long()           # float32 → int64 (truncates)
print("Labels as float:", as_float)
print("Features as int:", as_int)
print()

# ──────────────────────────────────────────────
# 5. NumPy ↔ PyTorch conversion
# ──────────────────────────────────────────────
# You will often load data with NumPy/Pandas and convert to PyTorch

np_array  = np.array([1.0, 2.0, 3.0])
pt_tensor = torch.from_numpy(np_array)     # shares memory!
back_to_np = pt_tensor.numpy()             # back to NumPy

print("NumPy array :", np_array)
print("PyTorch tensor:", pt_tensor)
print("Back to NumPy:", back_to_np)

# ──────────────────────────────────────────────
# 6. Device: CPU vs GPU
# ──────────────────────────────────────────────
# When a GPU is available, move tensors there for faster training

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")

t_on_device = torch.randn(3, 3).to(device)
print("Tensor device:", t_on_device.device)
# All tensors in an operation must be on the SAME device
