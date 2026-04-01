"""
NUMPY FOR ML - Part 6: Loss Functions
=======================================
A LOSS FUNCTION measures "how wrong is the model's prediction?"
Training = adjusting weights to make the loss as small as possible.

Common loss functions:
  - MSE (Mean Squared Error)       → regression (predicting a number)
  - MAE (Mean Absolute Error)      → regression (less sensitive to outliers)
  - Binary Cross-Entropy           → binary classification (yes/no)
  - Categorical Cross-Entropy      → multi-class classification

Run this file:  python 06_loss_functions.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. MSE — Mean Squared Error
# ──────────────────────────────────────────────
# Used when: predicting house prices, temperatures, stock prices
# Formula:  MSE = (1/n) × Σ (y_true - y_pred)²
# Why square? Penalizes big errors MORE than small ones

y_true = np.array([100.0, 200.0, 150.0, 300.0])   # actual house prices ($k)
y_pred = np.array([110.0, 190.0, 160.0, 280.0])   # model predictions ($k)

errors     = y_true - y_pred
sq_errors  = errors ** 2

mse = sq_errors.mean()
rmse = np.sqrt(mse)   # Root MSE — in the same units as y (dollars)

print("=== MSE (regression) ===")
print("True prices :", y_true)
print("Predictions :", y_pred)
print("Errors      :", errors)
print("MSE         :", mse)
print("RMSE        :", rmse.round(2), " ← error in $ thousands")
print()

# ──────────────────────────────────────────────
# 2. MAE — Mean Absolute Error
# ──────────────────────────────────────────────
# Formula: MAE = (1/n) × Σ |y_true - y_pred|
# Less sensitive to outliers than MSE (no squaring)

mae = np.abs(errors).mean()
print("=== MAE (regression) ===")
print("MAE:", mae)
print()

# Compare MSE vs MAE when there's an outlier
y_true2 = np.array([100.0, 200.0, 150.0, 300.0])
y_pred2 = np.array([110.0, 190.0, 160.0,  50.0])  # last prediction is terrible

mse2 = ((y_true2 - y_pred2) ** 2).mean()
mae2 = np.abs(y_true2 - y_pred2).mean()
print("With one bad outlier (predicted 50 instead of 300):")
print("  MSE =", mse2, " ← HUGE because 250² = 62500")
print("  MAE =", mae2, " ← less dramatic")
print()

# ──────────────────────────────────────────────
# 3. Binary Cross-Entropy (Log Loss)
# ──────────────────────────────────────────────
# Used when: classifying emails as spam/not-spam, disease yes/no
# Model outputs a probability p ∈ (0, 1) via Sigmoid
# Formula: BCE = -( y×log(p) + (1-y)×log(1-p) )

# 5 samples: true labels (0=not spam, 1=spam)
y_true_bin = np.array([1, 0, 1, 1, 0])
# Model's predicted probabilities
y_pred_bin = np.array([0.9, 0.1, 0.8, 0.3, 0.2])

epsilon = 1e-8   # tiny number to avoid log(0) which is undefined
bce = -(y_true_bin * np.log(y_pred_bin + epsilon)
        + (1 - y_true_bin) * np.log(1 - y_pred_bin + epsilon))

print("=== Binary Cross-Entropy ===")
print("True labels       :", y_true_bin)
print("Predicted probs   :", y_pred_bin)
print("Per-sample BCE    :", bce.round(4))
print("Average BCE (loss):", bce.mean().round(4))
print()
# Notice sample 3 (true=1, pred=0.3) has HIGH loss — model was wrong
# Notice sample 1 (true=1, pred=0.9) has LOW  loss — model was right

# ──────────────────────────────────────────────
# 4. Categorical Cross-Entropy
# ──────────────────────────────────────────────
# Used when: classifying into 3+ classes (cat/dog/bird, digit 0-9)
# Model outputs a probability vector via Softmax (sums to 1)
# Formula: CCE = -Σ y_true × log(y_pred)

# 3 samples, 3 classes (cat, dog, bird)
# One-hot labels:
y_true_cat = np.array([
    [1, 0, 0],   # sample 1 is a cat
    [0, 1, 0],   # sample 2 is a dog
    [0, 0, 1],   # sample 3 is a bird
])

# Model's predicted probabilities (each row sums to 1 after softmax)
y_pred_cat = np.array([
    [0.80, 0.15, 0.05],   # confident it's a cat ✓
    [0.10, 0.70, 0.20],   # thinks it's a dog   ✓
    [0.60, 0.30, 0.10],   # thinks it's a cat ✗ (wrong!)
])

epsilon = 1e-8
cce_per_sample = -(y_true_cat * np.log(y_pred_cat + epsilon)).sum(axis=1)
cce_loss = cce_per_sample.mean()

print("=== Categorical Cross-Entropy ===")
print("Per-sample loss:", cce_per_sample.round(4))
print("Average loss   :", cce_loss.round(4))
print()
# Sample 3 has highest loss because the model predicted "cat" (0.6)
# but true label was "bird" (it only predicted 0.1 probability for bird)

# ──────────────────────────────────────────────
# 5. How loss drives training — a simple visual
# ──────────────────────────────────────────────
# As prediction gets closer to truth, loss decreases

print("=== Loss decreases as prediction improves ===")
true_label = 1   # spam
for pred_prob in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
    loss = -(true_label * np.log(pred_prob + 1e-8))
    print(f"  predicted={pred_prob:.2f} → loss={loss:.4f}")
# Goal of training: update weights so predicted prob goes from 0.1 → 0.99
