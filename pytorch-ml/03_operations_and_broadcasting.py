"""
PYTORCH FOR ML - Part 3: Operations and Broadcasting
======================================================
Broadcasting works exactly like NumPy — PyTorch stretches smaller tensors
to match larger ones without copying data.

This is used constantly in ML for:
  - Normalizing features (subtract mean, divide by std)
  - Adding bias to every sample in a batch
  - Computing distances or similarities

Run this file:  python 03_operations_and_broadcasting.py
"""

import torch

# ──────────────────────────────────────────────
# 1. Element-wise arithmetic
# ──────────────────────────────────────────────

a = torch.tensor([1.0, 2.0, 3.0, 4.0])
b = torch.tensor([10.0, 20.0, 30.0, 40.0])

print("a + b :", a + b)
print("a - b :", a - b)
print("a * b :", a * b)
print("a / b :", a / b)
print("a ** 2:", a ** 2)
print("sqrt  :", torch.sqrt(b))
print()

# ──────────────────────────────────────────────
# 2. Scalar broadcast
# ──────────────────────────────────────────────

scores = torch.tensor([50.0, 70.0, 90.0, 40.0, 85.0])
boosted = scores + 10        # 10 broadcast to every element
print("Original :", scores)
print("After +10:", boosted)
print()

# ──────────────────────────────────────────────
# 3. Feature Normalization with broadcasting
# ──────────────────────────────────────────────
# ML models train better when features are on the same scale (mean≈0, std≈1)

X = torch.tensor([
    [80.0, 50.0, 60.0],
    [90.0, 70.0, 85.0],
    [40.0, 30.0, 55.0],
    [75.0, 65.0, 70.0],
])

col_mean = X.mean(dim=0)       # shape (3,) — one mean per column/feature
col_std  = X.std(dim=0)        # shape (3,) — one std  per column/feature

print("Column means:", col_mean)
print("Column stds :", col_std.round(decimals=2))

# Normalize: (value - mean) / std
# (4,3) - (3,) → broadcast mean across all 4 rows
X_norm = (X - col_mean) / col_std

print("\nNormalized X:\n", X_norm.round(decimals=3))
print("New means (should be ~0):", X_norm.mean(dim=0))
print("New stds  (should be ~1):", X_norm.std(dim=0).round(decimals=4))
print()

# ──────────────────────────────────────────────
# 4. Adding bias in a neural network layer
# ──────────────────────────────────────────────
# Every neuron has a bias added to its output:
#   output = X @ W + b
# b shape is (n_neurons,) — broadcast adds it to every sample in the batch

torch.manual_seed(1)
batch_size = 4
n_features = 3
n_neurons  = 2

X_batch = torch.rand(batch_size, n_features)          # (4, 3)
W       = torch.randn(n_features, n_neurons) * 0.1   # (3, 2)
b       = torch.tensor([0.5, -0.5])                  # (2,)

output = X_batch @ W + b    # (4,3)@(3,2)=(4,2), + (2,) broadcasts to (4,2)

print("X_batch shape:", X_batch.shape)
print("W       shape:", W.shape)
print("b       shape:", b.shape)
print("output  shape:", output.shape)
print("Layer output:\n", output.round(decimals=4))
print()

# ──────────────────────────────────────────────
# 5. Common math operations used in ML
# ──────────────────────────────────────────────

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

print("Input x       :", x)
print("torch.exp(x)  :", torch.exp(x).round(decimals=3))    # e^x — used in softmax
print("torch.log(x+4):", torch.log(x + 4).round(decimals=3)) # log — used in cross-entropy
print("torch.abs(x)  :", torch.abs(x))                      # |x| — used in MAE loss
print("torch.clamp(x, -1, 1):", torch.clamp(x, -1, 1))     # clip values — used in gradient clipping
print()

# ──────────────────────────────────────────────
# 6. Comparison operators
# ──────────────────────────────────────────────

scores2 = torch.tensor([85.0, 40.0, 92.0, 30.0, 75.0])
print("scores         :", scores2)
print("scores > 70    :", scores2 > 70)
print("any score > 90 :", (scores2 > 90).any())    # True if at least one
print("all scores > 20:", (scores2 > 20).all())    # True if every one
