"""
NUMPY FOR ML - Part 4: Dot Product and Matrix Math
====================================================
The DOT PRODUCT is the most important operation in ML.
Every neural network layer is basically: output = input @ weights + bias

Think of it as:
  - Each input feature is multiplied by a weight (how important is this feature?)
  - All those products are summed up → one output number
  - Do this for every neuron → matrix multiplication

Run this file:  python 04_dot_product_and_matrix_math.py
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. Dot product of two vectors (1D)
# ──────────────────────────────────────────────

# A student's exam scores
student = np.array([80.0, 90.0, 70.0])   # math, english, science

# Weights: how much each subject counts toward the final grade
weights = np.array([0.4, 0.3, 0.3])       # must sum to 1

# Final grade = weighted average = dot product
grade = np.dot(student, weights)
# Same as: 80*0.4 + 90*0.3 + 70*0.3
print("Scores :", student)
print("Weights:", weights)
print("Grade  :", grade)   # 80*0.4 + 90*0.3 + 70*0.3 = 32+27+21 = 80.0
print()

# ──────────────────────────────────────────────
# 2. Matrix multiplication  (the @ operator)
# ──────────────────────────────────────────────
# If we have MULTIPLE students and MULTIPLE output neurons:
#   X      shape (n_samples, n_features)   →  each row is a student
#   W      shape (n_features, n_outputs)   →  each column is a neuron
#   X @ W  shape (n_samples, n_outputs)    →  each row is a student's output

# 3 students, 3 features (scores)
X = np.array([
    [80.0, 90.0, 70.0],   # student 1
    [60.0, 55.0, 65.0],   # student 2
    [95.0, 85.0, 90.0],   # student 3
])

# 2 output neurons (e.g. predict "final grade" and "rank score")
W = np.array([
    [0.4, 0.5],   # weights for math    → [to neuron1, to neuron2]
    [0.3, 0.2],   # weights for english → [to neuron1, to neuron2]
    [0.3, 0.3],   # weights for science → [to neuron1, to neuron2]
])

output = X @ W   # (3,3) @ (3,2) → (3,2)
print("X (3 students × 3 features):\n", X)
print("\nW (3 features × 2 neurons):\n", W)
print("\nX @ W → output (3 students × 2 neurons):\n", output)
print()
# output[i, j] = dot product of student i's scores with neuron j's weights

# ──────────────────────────────────────────────
# 3. A complete neural network LAYER
# ──────────────────────────────────────────────
#   layer_output = X @ W + b

b = np.array([1.0, -0.5])   # bias: (2,) one per neuron

layer_out = X @ W + b       # (3,2) + (2,) → broadcast adds b to every row
print("With bias b =", b)
print("Layer output (X @ W + b):\n", layer_out)
print()

# ──────────────────────────────────────────────
# 4. Transpose  — flipping rows and columns
# ──────────────────────────────────────────────
# Transpose is needed in backpropagation (training).
# If W is (features, units),  W.T is (units, features)

print("W shape  :", W.shape)     # (3, 2)
print("W.T shape:", W.T.shape)   # (2, 3)
print("W.T:\n", W.T)
print()

# ──────────────────────────────────────────────
# 5. Cosine Similarity — how similar are two vectors?
# ──────────────────────────────────────────────
# Used in: recommendation systems, NLP, image search
# Formula: cos(θ) = (a · b) / (||a|| × ||b||)
# Result:  1 = same direction, 0 = perpendicular, -1 = opposite

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

student1 = np.array([80.0, 90.0, 70.0])
student2 = np.array([78.0, 88.0, 72.0])   # very similar to student1
student3 = np.array([30.0, 40.0, 35.0])   # very different

print("Similarity(student1, student2):", cosine_similarity(student1, student2).round(4))  # ≈ 1.0
print("Similarity(student1, student3):", cosine_similarity(student1, student3).round(4))  # lower
