"""
PYTORCH FOR ML - Part 5: Building Neural Networks with nn.Module
=================================================================
Instead of manually managing weights (w, b), PyTorch provides torch.nn —
a library of ready-made building blocks for neural networks.

Key classes:
  - nn.Linear      → a fully-connected layer  (y = x @ W.T + b)
  - nn.ReLU        → activation function
  - nn.Sigmoid     → activation for binary classification
  - nn.Softmax     → activation for multi-class classification
  - nn.Sequential  → stack layers in order, easy for simple networks
  - nn.Module      → base class to build your OWN custom network

Run this file:  python 05_nn_module_layers.py
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

# ──────────────────────────────────────────────
# 1. nn.Linear — the core building block
# ──────────────────────────────────────────────
# nn.Linear(in_features, out_features)
# Applies: output = input @ W.T + b
# PyTorch creates and manages W and b automatically

layer = nn.Linear(in_features=3, out_features=2)

print("=== nn.Linear (3 inputs → 2 outputs) ===")
print("Weight W shape:", layer.weight.shape)   # (2, 3) — note: transposed
print("Bias   b shape:", layer.bias.shape)     # (2,)
print()

# Pass a batch of 4 samples, each with 3 features
x_batch = torch.rand(4, 3)
output = layer(x_batch)
print("Input  shape:", x_batch.shape)   # (4, 3)
print("Output shape:", output.shape)    # (4, 2)
print("Output:\n", output.detach().round(decimals=4))
print()

# ──────────────────────────────────────────────
# 2. Activation functions as nn modules
# ──────────────────────────────────────────────

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

relu    = nn.ReLU()
sigmoid = nn.Sigmoid()
tanh    = nn.Tanh()

print("x       :", x)
print("ReLU    :", relu(x))
print("Sigmoid :", sigmoid(x).round(decimals=4))
print("Tanh    :", tanh(x).round(decimals=4))
print()

# ──────────────────────────────────────────────
# 3. nn.Sequential — stack layers in one line
# ──────────────────────────────────────────────
# Great for simple networks (input → hidden → output)

model = nn.Sequential(
    nn.Linear(4, 8),    # Layer 1: 4 inputs → 8 neurons
    nn.ReLU(),          # Activation
    nn.Linear(8, 4),    # Layer 2: 8 → 4 neurons
    nn.ReLU(),          # Activation
    nn.Linear(4, 1),    # Output:  4 → 1 output (e.g. regression)
    nn.Sigmoid(),       # Squash to (0,1) for binary classification
)

print("=== Sequential Model ===")
print(model)
print()

x_input = torch.rand(5, 4)      # 5 samples, 4 features
output  = model(x_input)
print("Input  shape:", x_input.shape)
print("Output shape:", output.shape)   # (5, 1)
print("Output:\n", output.detach().round(decimals=4))
print()

# ──────────────────────────────────────────────
# 4. nn.Module — build your own network class
# ──────────────────────────────────────────────
# This is the standard way professionals write PyTorch models.
# Define layers in __init__, define forward pass in forward().

class StudentPassPredictor(nn.Module):
    """
    Predicts whether a student will pass (1) or fail (0)
    based on their exam scores.

    Input : 3 features (math, english, science scores)
    Output: 1 probability (0=fail, 1=pass)
    """

    def __init__(self):
        super().__init__()           # always call this first

        # Define layers as attributes
        self.hidden1 = nn.Linear(3, 8)   # 3 inputs → 8 neurons
        self.hidden2 = nn.Linear(8, 4)   # 8 neurons → 4 neurons
        self.output  = nn.Linear(4, 1)   # 4 neurons → 1 output

        self.relu    = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """Define how data flows through the network (forward pass)."""
        x = self.relu(self.hidden1(x))    # Layer 1 + activation
        x = self.relu(self.hidden2(x))    # Layer 2 + activation
        x = self.sigmoid(self.output(x))  # Output  + squash to (0,1)
        return x


model2 = StudentPassPredictor()
print("=== Custom nn.Module ===")
print(model2)
print()

# Count parameters (weights + biases)
total_params = sum(p.numel() for p in model2.parameters())
print(f"Total trainable parameters: {total_params}")
print()

# Forward pass with a batch of 4 students (3 scores each)
scores = torch.tensor([
    [85.0, 90.0, 78.0],
    [40.0, 35.0, 50.0],
    [92.0, 88.0, 95.0],
    [30.0, 45.0, 38.0],
])

with torch.no_grad():              # no gradients needed for inference
    predictions = model2(scores)

print("Student scores:\n", scores)
print("Predicted pass probability:\n", predictions.round(decimals=4))
print("Predicted outcome (>0.5 = pass):", (predictions > 0.5).squeeze())
