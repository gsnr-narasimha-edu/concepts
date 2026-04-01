"""
PYTORCH FOR ML - Part 4: Autograd — Automatic Gradients
=========================================================
This is PyTorch's KILLER FEATURE that NumPy doesn't have.

When training a neural network:
  1. We do a "forward pass" → compute the prediction and loss
  2. We need gradients — "how should we change each weight to reduce loss?"
  3. PyTorch's autograd computes ALL gradients automatically with .backward()

Without autograd, we'd have to calculate derivatives by hand — impossible
for networks with millions of parameters.

Key idea:
  - Set requires_grad=True on tensors you want gradients for
  - After loss.backward(), each tensor has a .grad attribute
  - Use those gradients to update weights

Run this file:  python 04_autograd_gradients.py
"""

import torch

# ──────────────────────────────────────────────
# 1. Basic gradient computation
# ──────────────────────────────────────────────
# Mathematical example: y = x²
# dy/dx = 2x  → at x=3, gradient = 6

x = torch.tensor(3.0, requires_grad=True)   # tell PyTorch to track this

y = x ** 2          # forward: compute y
y.backward()        # backward: compute dy/dx automatically

print("x     :", x)
print("y=x²  :", y)
print("dy/dx :", x.grad)    # should be 2*3 = 6.0
print()

# ──────────────────────────────────────────────
# 2. Gradient of a more complex expression
# ──────────────────────────────────────────────
# z = 3x² + 2x + 1
# dz/dx = 6x + 2  → at x=2, gradient = 14

x = torch.tensor(2.0, requires_grad=True)

z = 3 * x**2 + 2 * x + 1
z.backward()

print("x        :", x)
print("z=3x²+2x+1:", z)
print("dz/dx    :", x.grad)    # should be 6*2+2 = 14.0
print()

# ──────────────────────────────────────────────
# 3. Gradient w.r.t. multiple parameters (like a neural network)
# ──────────────────────────────────────────────
# Linear model: y_pred = w * x + b
# Loss (MSE for one sample): L = (y_true - y_pred)²
# We want: dL/dw and dL/db

w = torch.tensor(2.0, requires_grad=True)    # weight — what we're learning
b = torch.tensor(0.5, requires_grad=True)    # bias   — what we're learning

x_val  = torch.tensor(3.0)   # input feature (no gradient needed)
y_true = torch.tensor(10.0)  # true label

y_pred = w * x_val + b       # forward: prediction = 2*3 + 0.5 = 6.5
loss   = (y_true - y_pred) ** 2   # MSE for one sample = (10 - 6.5)² = 12.25

loss.backward()               # compute dL/dw and dL/db automatically

print("w       :", w.item())
print("b       :", b.item())
print("y_pred  :", y_pred.item())
print("loss    :", loss.item())
print("dL/dw   :", w.grad.item())    # gradient tells us: "increase w → loss changes by this much"
print("dL/db   :", b.grad.item())
print()

# Manual check:  dL/dw = -2*(y_true - y_pred)*x = -2*3.5*3 = -21
print("Manual dL/dw:", (-2 * (y_true - y_pred) * x_val).item())
print()

# ──────────────────────────────────────────────
# 4. One step of Gradient Descent — updating weights
# ──────────────────────────────────────────────
# New weight = old weight - learning_rate * gradient
# (move in the direction that reduces loss)

lr = 0.01

print("=== One gradient descent step ===")
print(f"Before: w={w.item():.4f}  b={b.item():.4f}  loss={loss.item():.4f}")

# Update weights (use torch.no_grad() — don't track this operation!)
with torch.no_grad():
    w -= lr * w.grad
    b -= lr * b.grad

# Reset gradients to zero (IMPORTANT: otherwise they accumulate!)
w.grad.zero_()
b.grad.zero_()

# Forward pass again with new weights
y_pred_new = w * x_val + b
loss_new   = (y_true - y_pred_new) ** 2

print(f"After : w={w.item():.4f}  b={b.item():.4f}  loss={loss_new.item():.4f}")
print("Loss decreased:", loss_new.item() < loss.item())
print()

# ──────────────────────────────────────────────
# 5. Gradient computation graph — how PyTorch tracks operations
# ──────────────────────────────────────────────

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * 2).sum()   # y = 2*1 + 2*2 + 2*3 = 12
y.backward()

print("x     :", x)
print("y=2x  :", y)
print("dy/dx :", x.grad)   # [2, 2, 2] — each element's gradient = 2
print()

# ──────────────────────────────────────────────
# 6. Stopping gradient tracking — torch.no_grad()
# ──────────────────────────────────────────────
# During INFERENCE (prediction, not training), we don't need gradients.
# Disabling saves memory and speeds things up.

w = torch.tensor(2.0, requires_grad=True)
x_val = torch.tensor(5.0)

# During training: track gradients
pred_train = w * x_val
print("Training mode - grad_fn:", pred_train.grad_fn)   # shows gradient is tracked

# During inference: stop tracking
with torch.no_grad():
    pred_infer = w * x_val
print("Inference mode - grad_fn:", pred_infer.grad_fn)  # None — not tracked

# .detach() creates a tensor that shares data but stops gradient tracking
pred_detached = pred_train.detach()
print("Detached - grad_fn:", pred_detached.grad_fn)     # None
