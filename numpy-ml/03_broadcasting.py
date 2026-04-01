"""
NUMPY FOR ML - Part 3: Broadcasting
=====================================
Broadcasting is NumPy's ability to do math between arrays of DIFFERENT shapes
without writing loops. This is heavily used in ML for:
- Subtracting the mean from every sample  (normalization)
- Adding a bias to every output
- Scaling features

The Rule (align shapes from the RIGHT):
  Shape A:  (4, 3)
  Shape B:     (3,)   → treated as (1, 3) → stretched to (4, 3)
  Result:   (4, 3)    ✓

Run this file:  python 03_broadcasting.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. Scalar broadcast — simplest case
# ──────────────────────────────────────────────

scores = np.array([50, 70, 90, 40, 85])

# Add 10 bonus points to everyone (scalar broadcast to every element)
boosted = scores + 10
print("Original scores:", scores)
print("After +10 bonus:", boosted)
print()

# ──────────────────────────────────────────────
# 2. Row-vector broadcast (most common in ML)
# ──────────────────────────────────────────────

# Dataset: 4 students × 3 subjects
X = np.array([
    [80, 50, 60],
    [90, 70, 85],
    [40, 30, 55],
    [75, 65, 70],
], dtype=float)

# Subtract the MEAN of each subject (column) from every student
# This is called "mean centering" — removes bias in the data
col_mean = X.mean(axis=0)   # shape (3,) — one mean per column
print("Column means:", col_mean)

X_centered = X - col_mean   # (4,3) - (3,) → broadcast mean across all 4 rows
print("\nMean-centered X:\n", X_centered.round(2))
print("New column means (should be ~0):", X_centered.mean(axis=0).round(10))
print()

# ──────────────────────────────────────────────
# 3. Feature Normalization (StandardScaler in numpy)
# ──────────────────────────────────────────────
# ML models train better when features have mean≈0 and std≈1
# Formula: (value - mean) / std

col_std = X.std(axis=0)     # shape (3,)
print("Column std devs:", col_std.round(2))

X_normalized = (X - col_mean) / col_std   # both broadcasts happen together
print("\nNormalized X:\n", X_normalized.round(3))
print("New means:", X_normalized.mean(axis=0).round(10))    # ≈ 0
print("New stds :", X_normalized.std(axis=0).round(10))     # ≈ 1
print()

# ──────────────────────────────────────────────
# 4. Column-vector broadcast
# ──────────────────────────────────────────────

# Subtract each student's average score from all their own scores
# "How did each student perform relative to their own average?"
row_mean = X.mean(axis=1, keepdims=True)   # shape (4,1) — one mean per row
print("Row means (each student's average):\n", row_mean.round(2))

X_row_centered = X - row_mean   # (4,3) - (4,1) → broadcast across each row
print("Row-centered X (relative to own average):\n", X_row_centered.round(2))
print()

# ──────────────────────────────────────────────
# 5. Adding bias in a neural network layer
# ──────────────────────────────────────────────
# In a neural network:  output = X @ W + b
# X has shape (batch_size, features)
# W has shape (features, units)
# b has shape (units,)  — bias is added to EVERY sample in the batch

batch_size = 4
features   = 3
units      = 2   # 2 neurons in this layer

rng = np.random.default_rng(seed=1)
X_batch  = rng.random((batch_size, features))   # (4, 3)
W        = rng.standard_normal((features, units))  # (3, 2)
b        = np.array([0.5, -0.5])                # (2,) — one bias per neuron

# Matrix multiply + bias (broadcasting)
output = X_batch @ W + b   # (4,3)@(3,2) = (4,2), then + (2,) broadcasts to (4,2)

print("X_batch shape:", X_batch.shape)
print("W shape      :", W.shape)
print("b shape      :", b.shape)
print("output shape :", output.shape)
print("Output (layer activations before activation fn):\n", output.round(4))
