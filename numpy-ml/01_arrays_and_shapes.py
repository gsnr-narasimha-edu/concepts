"""
NUMPY FOR ML - Part 1: Arrays and Shapes
=========================================
In ML, everything is a number stored in an array (called a "tensor" in deep learning).
- A single data point  → 1D array  e.g. [age, salary, score]
- A dataset            → 2D array  e.g. 100 rows × 3 features
- A batch of images    → 3D array  e.g. 32 images × 28 pixels × 28 pixels

Run this file:  python 01_arrays_and_shapes.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. Creating arrays
# ──────────────────────────────────────────────

# One data point with 3 features (age, income, score)
sample = np.array([25, 50000, 8.5])
print("One data point:", sample)
print("Shape:", sample.shape)        # (3,) → 3 features
print("Data type:", sample.dtype)    # float64 or int64

print()

# A small dataset: 4 students × 3 exam scores
dataset = np.array([
    [85, 90, 78],   # student 1
    [70, 65, 80],   # student 2
    [92, 88, 95],   # student 3
    [60, 72, 68],   # student 4
])
print("Dataset (4 students, 3 exams):\n", dataset)
print("Shape:", dataset.shape)   # (4, 3) → (rows=samples, cols=features)
print("Rows (samples)  :", dataset.shape[0])
print("Columns (features):", dataset.shape[1])

print()

# ──────────────────────────────────────────────
# 2. Why dtype matters in ML
# ──────────────────────────────────────────────
# Neural networks need float32 (not int) because they use decimals during training.

int_array = np.array([1, 2, 3])
float_array = int_array.astype(np.float32)   # convert to float

print("int array  :", int_array,   " dtype:", int_array.dtype)
print("float array:", float_array, " dtype:", float_array.dtype)
# float32 uses less memory than float64 — important on GPUs

print()

# ──────────────────────────────────────────────
# 3. Useful array factories in ML
# ──────────────────────────────────────────────

# zeros → used to initialize weight matrices before training
weights = np.zeros((3, 2))
print("Zero weight matrix (3 inputs → 2 outputs):\n", weights)

# ones → useful for bias vectors, masks
bias = np.ones(2)
print("Bias vector:", bias)

# Random → initialize weights (we never start with all zeros in real networks)
rng = np.random.default_rng(seed=42)   # seed=42 makes results reproducible
random_weights = rng.standard_normal((3, 2))  # small random numbers
print("Random weight matrix:\n", random_weights.round(4))

print()

# ──────────────────────────────────────────────
# 4. Inspecting arrays — habit to build early
# ──────────────────────────────────────────────

X = rng.random((100, 5)).astype(np.float32)   # 100 samples, 5 features
print("Dataset X")
print("  shape    :", X.shape)      # (100, 5)
print("  ndim     :", X.ndim)       # 2  (2D array)
print("  dtype    :", X.dtype)      # float32
print("  size     :", X.size)       # 500 total numbers
print("  memory   :", X.nbytes, "bytes")   # 500 × 4 bytes = 2000 bytes
