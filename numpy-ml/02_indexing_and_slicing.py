"""
NUMPY FOR ML - Part 2: Indexing and Slicing
=============================================
In ML you constantly need to:
- Pick specific rows (samples) from your dataset
- Separate features (X) from labels (y)
- Select a mini-batch for training
- Filter out samples based on a condition

Run this file:  python 02_indexing_and_slicing.py
"""

import numpy as np

# Our tiny dataset: 6 students
# Columns: [math_score, english_score, science_score, passed(1/0)]
data = np.array([
    [85, 90, 78, 1],
    [40, 35, 50, 0],
    [92, 88, 95, 1],
    [30, 45, 38, 0],
    [75, 80, 70, 1],
    [55, 60, 58, 0],
])

print("Full dataset:\n", data)
print()

# ──────────────────────────────────────────────
# 1. Separate features (X) and labels (y)
# ──────────────────────────────────────────────
# In ML:  X = inputs to the model,  y = what we want to predict

X = data[:, :3]   # all rows, first 3 columns = features
y = data[:, 3]    # all rows, last column = label

print("Features X (inputs):\n", X)
print("\nLabels y (what to predict):", y)
print()

# ──────────────────────────────────────────────
# 2. Picking a mini-batch (random subset for training)
# ──────────────────────────────────────────────
# Neural networks train on small "batches" — not the whole dataset at once.

rng = np.random.default_rng(seed=0)
batch_size = 3
batch_indices = rng.choice(len(X), size=batch_size, replace=False)
print("Batch indices chosen:", batch_indices)

X_batch = X[batch_indices]   # select those rows
y_batch = y[batch_indices]
print("X batch:\n", X_batch)
print("y batch:", y_batch)
print()

# ──────────────────────────────────────────────
# 3. Boolean (mask) indexing — filter by condition
# ──────────────────────────────────────────────
# "Give me only the students who passed"

passed_mask = y == 1                  # [True, False, True, False, True, False]
print("Passed mask:", passed_mask)

X_passed = X[passed_mask]            # only rows where y=1
y_passed = y[passed_mask]
print("Passed students features:\n", X_passed)
print("Their labels:", y_passed)
print()

# "Give me students whose math score > 70"
high_math_mask = X[:, 0] > 70        # column 0 = math score
print("High math scorers:\n", X[high_math_mask])
print()

# ──────────────────────────────────────────────
# 4. Train / Test split (the manual way)
# ──────────────────────────────────────────────
# In ML we always split data: train the model on one part, test on another.

n_samples = len(X)                          # 6
n_train   = int(0.7 * n_samples)           # 70% for training = 4

# Shuffle indices first so split is random
indices = rng.permutation(n_samples)        # e.g. [3, 0, 5, 1, 4, 2]
print("Shuffled indices:", indices)

train_idx = indices[:n_train]               # first 70%
test_idx  = indices[n_train:]               # remaining 30%

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test  set: {X_test.shape[0]} samples")
print("X_train:\n", X_train)
print("y_train:", y_train)
