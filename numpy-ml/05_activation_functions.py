"""
NUMPY FOR ML - Part 5: Activation Functions
=============================================
After a layer computes  z = X @ W + b,
we pass z through an "activation function" to introduce NON-LINEARITY.

Without non-linearity, stacking many layers is the same as one layer —
the network could not learn complex patterns like images or language.

Common activation functions:
  - Sigmoid  → binary classification (output between 0 and 1)
  - ReLU     → hidden layers (most popular today)
  - Softmax  → multi-class classification (outputs sum to 1 = probabilities)
  - Tanh     → output between -1 and 1

Run this file:  python 05_activation_functions.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. Sigmoid   σ(z) = 1 / (1 + e^(-z))
# ──────────────────────────────────────────────
# Squashes any number to the range (0, 1)
# Used in the OUTPUT layer for binary classification
# (Is this email spam?  → 0.0 = No, 1.0 = Yes)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
print("z        :", z)
print("sigmoid  :", sigmoid(z).round(4))
#   z very negative → output near 0
#   z = 0           → output = 0.5
#   z very positive → output near 1
print()

# ──────────────────────────────────────────────
# 2. ReLU   f(z) = max(0, z)
# ──────────────────────────────────────────────
# The most widely used activation in HIDDEN layers
# Simple: if z < 0, output 0; if z ≥ 0, output z unchanged
# Why? It's fast, avoids vanishing gradients, works great in practice

def relu(z):
    return np.maximum(0, z)

z2 = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])
print("z        :", z2)
print("ReLU     :", relu(z2))
# [-3, -1, 0] → 0   (negative inputs "die")
# [2,  5]     → [2, 5]  (positive pass through)
print()

# Leaky ReLU — fixes the "dying ReLU" problem by allowing small negative output
def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)

print("Leaky ReLU:", leaky_relu(z2))
print()

# ──────────────────────────────────────────────
# 3. Tanh   f(z) = (e^z - e^(-z)) / (e^z + e^(-z))
# ──────────────────────────────────────────────
# Similar to sigmoid but output is in (-1, 1) → zero-centered
# Used in RNNs (recurrent networks), sometimes in hidden layers

def tanh(z):
    return np.tanh(z)   # NumPy has this built in

print("z    :", z)
print("tanh :", tanh(z).round(4))
print()

# ──────────────────────────────────────────────
# 4. Softmax — for multi-class classification
# ──────────────────────────────────────────────
# Turns a vector of raw scores into PROBABILITIES that sum to 1
# e.g. "Is this image a cat (0), dog (1), or bird (2)?"

def softmax(z):
    # Subtract max for numerical stability (prevents overflow in exp)
    e_z = np.exp(z - np.max(z))
    return e_z / e_z.sum()

raw_scores = np.array([2.0, 1.0, 0.1])   # cat=2.0, dog=1.0, bird=0.1
probs = softmax(raw_scores)

print("Raw scores (logits):", raw_scores)
print("Softmax probabilities:", probs.round(4))
print("Sum of probabilities:", probs.sum())   # must be 1.0
print("Predicted class: index", np.argmax(probs), "→ cat")
print()

# ──────────────────────────────────────────────
# 5. Putting it all together — one forward pass
# ──────────────────────────────────────────────
# Input → Linear transform → Activation → Output

rng = np.random.default_rng(seed=7)

# One sample: 4 features (e.g. pixel values)
x = np.array([0.5, 0.8, 0.2, 0.9])

# Hidden layer: 4 inputs → 3 neurons
W1 = rng.standard_normal((4, 3)) * 0.1   # small random weights
b1 = np.zeros(3)

z1 = x @ W1 + b1     # linear: (4,) @ (4,3) + (3,) → (3,)
a1 = relu(z1)         # activation: apply ReLU

print("=== Forward Pass (one sample) ===")
print("Input x          :", x)
print("After linear z1  :", z1.round(4))
print("After ReLU a1    :", a1.round(4))

# Output layer: 3 neurons → 3 classes
W2 = rng.standard_normal((3, 3)) * 0.1
b2 = np.zeros(3)

z2 = a1 @ W2 + b2     # (3,) @ (3,3) + (3,) → (3,)
a2 = softmax(z2)       # probabilities for 3 classes

print("After linear z2  :", z2.round(4))
print("Softmax probs a2 :", a2.round(4))
print("Predicted class  :", np.argmax(a2))
