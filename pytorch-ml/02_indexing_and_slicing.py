"""
PYTORCH FOR ML - Part 2: Indexing and Slicing
===============================================
In ML you constantly need to:
  - Separate features (X) from labels (y)
  - Pick a mini-batch of samples for training
  - Filter samples by condition
  - Split data into train / test sets

Indexing in PyTorch works almost identically to NumPy.

Run this file:  python 02_indexing_and_slicing.py
"""

import torch

# Dataset: 6 students
# Columns: [math_score, english_score, science_score, passed(1=yes, 0=no)]
data = torch.tensor([
    [85.0, 90.0, 78.0, 1.0],
    [40.0, 35.0, 50.0, 0.0],
    [92.0, 88.0, 95.0, 1.0],
    [30.0, 45.0, 38.0, 0.0],
    [75.0, 80.0, 70.0, 1.0],
    [55.0, 60.0, 58.0, 0.0],
])

print("Full dataset:\n", data)
print()

# ──────────────────────────────────────────────
# 1. Separate Features (X) and Labels (y)
# ──────────────────────────────────────────────

X = data[:, :3]   # all rows, first 3 cols = features
y = data[:, 3]    # all rows, last col = label

print("Features X (inputs):\n", X)
print("\nLabels y (what to predict):", y)
print()

# ──────────────────────────────────────────────
# 2. Selecting a single sample or feature
# ──────────────────────────────────────────────

print("First student (row 0):", X[0])
print("Math scores (col 0)  :", X[:, 0])
print("Student 2, Science   :", X[2, 2])   # row 2, col 2
print()

# ──────────────────────────────────────────────
# 3. Slicing rows (mini-batches)
# ──────────────────────────────────────────────
# Neural networks train on small "batches" — not the whole dataset at once

batch_size = 3
X_batch = X[:batch_size]    # first 3 rows
y_batch = y[:batch_size]
print("First mini-batch (3 samples):\n", X_batch)
print("Batch labels:", y_batch)
print()

# ──────────────────────────────────────────────
# 4. Boolean (Mask) Indexing
# ──────────────────────────────────────────────
# "Give me only the students who passed"

passed_mask = y == 1.0                     # [True, False, True, False, True, False]
print("Passed mask:", passed_mask)

X_passed = X[passed_mask]                  # select rows where True
y_passed = y[passed_mask]
print("Passed students:\n", X_passed)
print("Their labels   :", y_passed)
print()

# "Give me students with math score > 70"
high_math = X[:, 0] > 70.0
print("High math scorers:\n", X[high_math])
print()

# ──────────────────────────────────────────────
# 5. Fancy Indexing (select specific rows by index)
# ──────────────────────────────────────────────

indices = torch.tensor([0, 2, 4])          # student 1, 3, 5
X_selected = X[indices]
print("Students at indices [0,2,4]:\n", X_selected)
print()

# ──────────────────────────────────────────────
# 6. Train / Test Split (manual)
# ──────────────────────────────────────────────

n_samples = X.shape[0]                     # 6
n_train   = int(0.7 * n_samples)           # 70% = 4 samples

torch.manual_seed(0)
shuffled = torch.randperm(n_samples)       # random order e.g. [3,0,5,1,4,2]
print("Shuffled indices:", shuffled)

train_idx = shuffled[:n_train]
test_idx  = shuffled[n_train:]

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

print(f"\nTrain: {X_train.shape[0]} samples")
print(f"Test : {X_test.shape[0]} samples")
print("X_train:\n", X_train)
print("y_train:", y_train)

# ──────────────────────────────────────────────
# 7. torch.where — conditional selection
# ──────────────────────────────────────────────
# Like np.where: if condition → value_if_true, else value_if_false

scores = torch.tensor([85.0, 40.0, 92.0, 30.0, 75.0, 55.0])
capped = torch.where(scores > 80, torch.tensor(80.0), scores)
print("\nOriginal :", scores)
print("Capped at 80:", capped)
