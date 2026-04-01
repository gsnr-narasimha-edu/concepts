"""
NUMPY FOR ML - Part 8: Putting It All Together
================================================
We'll build a LINEAR REGRESSION model from scratch using ONLY NumPy.
This uses EVERY concept from the previous files:
  - Arrays and shapes     (file 01)
  - Indexing / slicing    (file 02)
  - Broadcasting          (file 03)
  - Dot product / matmul  (file 04)
  - Loss functions        (file 06)
  - Statistics            (file 07)

Goal: Predict house prices from house size.

Run this file:  python 08_putting_it_together_linear_regression.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. Generate synthetic data
# ──────────────────────────────────────────────
# True relationship: price = 3.5 × size + 50  (in $thousands)

rng = np.random.default_rng(seed=42)

n_samples = 50
size_sqft = rng.uniform(800, 3000, n_samples)           # house sizes
noise     = rng.normal(0, 20, n_samples)                # real data is noisy
price     = 3.5 * size_sqft / 100 + 50 + noise         # price in $k, true slope=3.5/100

print(f"Dataset: {n_samples} houses")
print(f"Size range:  {size_sqft.min():.0f} – {size_sqft.max():.0f} sqft")
print(f"Price range: ${price.min():.1f}k – ${price.max():.1f}k")
print()

# ──────────────────────────────────────────────
# 2. Normalize features (always do this in ML!)
# ──────────────────────────────────────────────

size_mean = size_sqft.mean()
size_std  = size_sqft.std()
X = (size_sqft - size_mean) / size_std   # z-score normalization

print(f"Feature mean before: {size_sqft.mean():.1f}  after: {X.mean():.4f}")
print(f"Feature std  before: {size_sqft.std():.1f}  after: {X.std():.4f}")
print()

# ──────────────────────────────────────────────
# 3. Train / Test split  (80/20)
# ──────────────────────────────────────────────

indices   = rng.permutation(n_samples)
n_train   = int(0.8 * n_samples)

train_idx = indices[:n_train]
test_idx  = indices[n_train:]

X_train, y_train = X[train_idx], price[train_idx]
X_test,  y_test  = X[test_idx],  price[test_idx]

print(f"Train: {len(X_train)} samples,  Test: {len(X_test)} samples")
print()

# ──────────────────────────────────────────────
# 4. Train using Gradient Descent
# ──────────────────────────────────────────────
# Linear model:  y_pred = w * x + b
# Goal: find w and b that minimize MSE loss
#
# Gradient tells us: "which direction should we move w and b to reduce loss?"
# w = w - learning_rate * gradient_w
# b = b - learning_rate * gradient_b

w = 0.0          # start with zero weight
b = 0.0          # start with zero bias
lr = 0.1         # learning rate — how big each step is
n_epochs = 100   # how many passes through training data

print("=== Training with Gradient Descent ===")
loss_history = []

for epoch in range(n_epochs):
    # --- Forward pass: compute predictions ---
    y_pred = w * X_train + b          # broadcasting: w and b are scalars

    # --- Compute loss (MSE) ---
    error = y_pred - y_train           # (n_train,)
    loss  = (error ** 2).mean()        # scalar
    loss_history.append(loss)

    # --- Backward pass: compute gradients ---
    # Gradient of MSE w.r.t w:  (2/n) * Σ error * x
    # Gradient of MSE w.r.t b:  (2/n) * Σ error
    grad_w = (2 / len(X_train)) * (error * X_train).sum()
    grad_b = (2 / len(X_train)) * error.sum()

    # --- Update weights ---
    w -= lr * grad_w
    b -= lr * grad_b

    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1:3d}:  loss={loss:.4f}  w={w:.4f}  b={b:.4f}")

print()

# ──────────────────────────────────────────────
# 5. Evaluate on test set
# ──────────────────────────────────────────────

y_test_pred = w * X_test + b

test_mse  = ((y_test - y_test_pred) ** 2).mean()
test_rmse = np.sqrt(test_mse)
test_mae  = np.abs(y_test - y_test_pred).mean()

ss_res = ((y_test - y_test_pred) ** 2).sum()
ss_tot = ((y_test - y_test.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot

print("=== Test Set Results ===")
print(f"RMSE : ${test_rmse:.2f}k   ← average prediction error")
print(f"MAE  : ${test_mae:.2f}k")
print(f"R²   : {r2:.4f}        ← 1.0 = perfect, 0.0 = no better than mean")
print()

# ──────────────────────────────────────────────
# 6. Check learned vs true parameters
# ──────────────────────────────────────────────
# Our normalized x means w is in units of "price per std-dev of size"
# True slope was 3.5/100 per sqft = 3.5/100 * size_std per std-dev

true_w_normalized = (3.5 / 100) * size_std
print(f"=== Learned vs True Parameters ===")
print(f"Learned  w (slope) : {w:.4f}")
print(f"Expected w (approx): {true_w_normalized:.4f}")
print(f"Learned  b (bias)  : {b:.4f}")
print(f"Expected b (approx): ~{price.mean():.1f}  (mean price)")
print()

# ──────────────────────────────────────────────
# 7. Make predictions on new houses
# ──────────────────────────────────────────────

new_sizes = np.array([1000, 1500, 2000, 2500])
new_X = (new_sizes - size_mean) / size_std    # normalize with SAME mean/std!
new_pred = w * new_X + b

print("=== Predictions for New Houses ===")
for size, pred in zip(new_sizes, new_pred):
    print(f"  {size} sqft → predicted price: ${pred:.1f}k")

print()
print(f"Loss went from {loss_history[0]:.1f} → {loss_history[-1]:.4f} during training")
print("Training complete!")
