"""
PYTORCH FOR ML - Part 7: Optimizer and the Training Loop
==========================================================
The TRAINING LOOP is the heartbeat of every ML model.
It repeats for many epochs (full passes through the data):

    for each epoch:
        1. Forward pass   → model predicts
        2. Loss           → measure how wrong the prediction is
        3. Backward pass  → compute gradients (autograd does this)
        4. Optimizer step → update weights to reduce loss
        5. Zero gradients → reset for next iteration

Optimizers automate step 4. Common choices:
  - SGD   (Stochastic Gradient Descent)  — simple, classic
  - Adam  (Adaptive Moment Estimation)   — faster, most popular today

Run this file:  python 07_optimizer_training_loop.py
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

# ──────────────────────────────────────────────
# 1. Generate synthetic data
# ──────────────────────────────────────────────
# True relationship: price = 0.035 × size + 50
# We'll teach the model to discover this from data

n = 60
size  = torch.randint(800, 3000, (n,)).float()           # house sizes
noise = torch.randn(n) * 20                              # random noise
price = 0.035 * size + 50 + noise                       # true prices

# Normalize size feature (always do this in ML!)
size_mean = size.mean()
size_std  = size.std()
X = ((size - size_mean) / size_std).unsqueeze(1)        # shape: (60, 1)
y = price.unsqueeze(1)                                  # shape: (60, 1)

# Train/test split 80/20
idx     = torch.randperm(n)
X_train, y_train = X[idx[:48]], y[idx[:48]]
X_test,  y_test  = X[idx[48:]], y[idx[48:]]

print(f"Train: {X_train.shape[0]} samples   Test: {X_test.shape[0]} samples")
print()

# ──────────────────────────────────────────────
# 2. Define the model and optimizer
# ──────────────────────────────────────────────

model     = nn.Linear(1, 1)          # 1 input feature → 1 output (price)
criterion = nn.MSELoss()             # loss function
optimizer = torch.optim.Adam(        # optimizer — manages weight updates
    model.parameters(),
    lr=0.05                          # learning rate: how big each step is
)

print("Initial weights — w:", model.weight.item():.4f, " b:", model.bias.item():.4f)
print()

# ──────────────────────────────────────────────
# 3. The Training Loop
# ──────────────────────────────────────────────

n_epochs = 200
print("=== Training ===")

for epoch in range(n_epochs):

    # ── Step 1: Set model to training mode ──────
    model.train()

    # ── Step 2: Forward pass ─────────────────────
    y_pred = model(X_train)                   # model makes predictions

    # ── Step 3: Compute loss ──────────────────────
    loss = criterion(y_pred, y_train)

    # ── Step 4: Zero out old gradients ───────────
    # IMPORTANT: gradients accumulate by default — must reset each step
    optimizer.zero_grad()

    # ── Step 5: Backward pass (autograd) ─────────
    loss.backward()                            # compute gradients

    # ── Step 6: Update weights ───────────────────
    optimizer.step()                           # w = w - lr * gradient

    if (epoch + 1) % 40 == 0:
        print(f"  Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | "
              f"w: {model.weight.item():.4f} | b: {model.bias.item():.4f}")

print()

# ──────────────────────────────────────────────
# 4. Evaluate on test set
# ──────────────────────────────────────────────

model.eval()                         # set to evaluation mode (disables dropout etc.)
with torch.no_grad():                # no gradients needed for evaluation
    y_test_pred = model(X_test)
    test_loss   = criterion(y_test_pred, y_test)

# Metrics
errors  = (y_test - y_test_pred).squeeze()
mae     = errors.abs().mean().item()
rmse    = (errors ** 2).mean().sqrt().item()

ss_res  = ((y_test - y_test_pred) ** 2).sum().item()
ss_tot  = ((y_test - y_test.mean()) ** 2).sum().item()
r2      = 1 - ss_res / ss_tot

print("=== Test Set Results ===")
print(f"RMSE : ${rmse:.2f}k   ← average error in dollars")
print(f"MAE  : ${mae:.2f}k")
print(f"R²   : {r2:.4f}   ← 1.0 = perfect prediction")
print()

# ──────────────────────────────────────────────
# 5. Compare SGD vs Adam (quick demo)
# ──────────────────────────────────────────────
# Adam adapts the learning rate for each parameter — converges faster

def train_model(optimizer_name, epochs=100):
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    if optimizer_name == "SGD":
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
    else:
        opt = torch.optim.Adam(m.parameters(), lr=0.05)

    for _ in range(epochs):
        pred = m(X_train)
        loss = criterion(pred, y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()

sgd_loss  = train_model("SGD")
adam_loss = train_model("Adam")
print("=== SGD vs Adam (after 100 epochs) ===")
print(f"SGD  final loss: {sgd_loss:.4f}")
print(f"Adam final loss: {adam_loss:.4f}")
print("Adam usually converges faster in practice")
print()

# ──────────────────────────────────────────────
# 6. Predict on new houses
# ──────────────────────────────────────────────

new_sizes = torch.tensor([1000.0, 1500.0, 2000.0, 2500.0])
new_X     = ((new_sizes - size_mean) / size_std).unsqueeze(1)

model.eval()
with torch.no_grad():
    new_preds = model(new_X)

print("=== Predictions for New Houses ===")
for size_val, pred in zip(new_sizes.tolist(), new_preds.squeeze().tolist()):
    print(f"  {int(size_val)} sqft → ${pred:.1f}k")
