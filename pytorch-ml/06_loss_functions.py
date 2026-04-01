"""
PYTORCH FOR ML - Part 6: Loss Functions
=========================================
A loss function measures "how wrong is the model's prediction?"
Training = adjusting weights to make this loss as small as possible.

PyTorch has all common loss functions built-in in torch.nn:
  - nn.MSELoss              → regression (predict a number)
  - nn.BCELoss              → binary classification (yes/no)
  - nn.BCEWithLogitsLoss    → same, but safer (preferred in practice)
  - nn.CrossEntropyLoss     → multi-class classification

Run this file:  python 06_loss_functions.py
"""

import torch
import torch.nn as nn

# ──────────────────────────────────────────────
# 1. MSELoss — Mean Squared Error
# ──────────────────────────────────────────────
# Use when: predicting house prices, temperatures, any continuous number
# Formula: MSE = (1/n) × Σ (y_true - y_pred)²

mse_loss = nn.MSELoss()

y_true = torch.tensor([100.0, 200.0, 150.0, 300.0])   # actual prices
y_pred = torch.tensor([110.0, 190.0, 160.0, 280.0])   # model predictions

loss = mse_loss(y_pred, y_true)
print("=== MSELoss (Regression) ===")
print("True values :", y_true)
print("Predictions :", y_pred)
print("MSE Loss    :", loss.item())
print()

# Effect of a bad prediction
y_pred_bad = torch.tensor([110.0, 190.0, 160.0, 50.0])   # last one is terrible
loss_bad   = mse_loss(y_pred_bad, y_true)
print("With one bad prediction — Loss:", loss_bad.item(), " (much higher!)")
print()

# ──────────────────────────────────────────────
# 2. BCEWithLogitsLoss — Binary Cross-Entropy
# ──────────────────────────────────────────────
# Use when: spam/not-spam, pass/fail, fraud/not-fraud
# "Logits" means raw scores BEFORE sigmoid — more numerically stable
# PyTorch applies sigmoid internally

bce_loss = nn.BCEWithLogitsLoss()

# Raw model outputs (logits, can be any real number)
logits = torch.tensor([ 2.0,  -1.5,  3.0,  -0.5,  1.0])
# True labels (1=spam, 0=not spam)
y_true_bin = torch.tensor([1.0,   0.0,  1.0,   0.0,  1.0])

loss = bce_loss(logits, y_true_bin)
print("=== BCEWithLogitsLoss (Binary Classification) ===")
print("Logits      :", logits)
print("True labels :", y_true_bin)
print("BCE Loss    :", loss.item().round(4) if hasattr(loss.item(), 'round') else round(loss.item(), 4))
print()

# Convert logits to probabilities (just for understanding)
probs = torch.sigmoid(logits)
print("Probabilities (after sigmoid):", probs.round(decimals=3))
print("Predicted class (>0.5 = spam):", (probs > 0.5).int())
print()

# ──────────────────────────────────────────────
# 3. CrossEntropyLoss — Multi-Class Classification
# ──────────────────────────────────────────────
# Use when: predicting 3+ classes (cat/dog/bird, digit 0-9)
# Input:  raw logits for each class  shape (batch, n_classes)
# Target: integer class index        shape (batch,)
# PyTorch applies softmax internally

ce_loss = nn.CrossEntropyLoss()

# 3 samples, 3 classes (cat=0, dog=1, bird=2)
logits_mc = torch.tensor([
    [ 2.0,  0.5,  0.1],   # sample 1: likely cat   (true: cat=0)
    [ 0.2,  1.8,  0.3],   # sample 2: likely dog   (true: dog=1)
    [ 1.5,  0.4,  0.2],   # sample 3: likely cat   (true: bird=2 ← WRONG!)
])
y_true_mc = torch.tensor([0, 1, 2])   # class indices (not one-hot)

loss = ce_loss(logits_mc, y_true_mc)
print("=== CrossEntropyLoss (Multi-class) ===")
print("Logits:\n", logits_mc)
print("True classes:", y_true_mc)
print("CE Loss     :", round(loss.item(), 4))
print()

# Convert to probabilities
probs_mc = torch.softmax(logits_mc, dim=1)
print("Probabilities (softmax):\n", probs_mc.round(decimals=3))
print("Predictions (argmax)  :", probs_mc.argmax(dim=1))
print("Correct?              :", probs_mc.argmax(dim=1) == y_true_mc)
print()

# ──────────────────────────────────────────────
# 4. How loss changes during training
# ──────────────────────────────────────────────
# As the model's prediction improves, loss decreases

print("=== Loss decreases as prediction improves ===")
print("(True label = 1 = spam)")
bce = nn.BCEWithLogitsLoss()
true = torch.tensor([1.0])
for logit in [-3.0, -1.0, 0.0, 1.0, 2.0, 4.0]:
    raw = torch.tensor([logit])
    prob = torch.sigmoid(raw).item()
    loss_val = bce(raw, true).item()
    print(f"  logit={logit:5.1f}  prob={prob:.3f}  loss={loss_val:.4f}")
print("  Goal: drive logit higher so prob → 1.0 and loss → 0.0")
