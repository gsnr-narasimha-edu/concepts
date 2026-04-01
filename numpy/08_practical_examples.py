"""
NumPy Basics - Part 8: Practical ML/Data-Science Examples
"""
import numpy as np

rng = np.random.default_rng(42)

# ─── 1. Standardization (Z-score) ─────────────────────────────────────────────

data = rng.normal(loc=50, scale=10, size=(100, 3))   # 100 samples, 3 features
mean = data.mean(axis=0)                             # (3,)
std  = data.std(axis=0)                              # (3,)
standardized = (data - mean) / std                   # broadcasting
print("Mean after standardization:", standardized.mean(axis=0).round(6))
print("Std  after standardization:", standardized.std(axis=0).round(6))

# ─── 2. Euclidean Distance Matrix ────────────────────────────────────────────

points = rng.random((5, 2))   # 5 points in 2-D
# ||a - b||² = sum((a-b)²)
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]   # (5,5,2)
dist_matrix = np.sqrt((diff ** 2).sum(axis=-1))               # (5,5)
print("\nEuclidean distance matrix (5 points):\n", dist_matrix.round(3))

# ─── 3. Dot-product Similarity / Cosine Similarity ───────────────────────────

vecs = rng.random((4, 3))
norms = np.linalg.norm(vecs, axis=1, keepdims=True)  # (4,1)
unit_vecs = vecs / norms                              # (4,3)
cosine_sim = unit_vecs @ unit_vecs.T                  # (4,4)
print("\nCosine similarity matrix:\n", cosine_sim.round(3))

# ─── 4. One-hot Encoding ─────────────────────────────────────────────────────

labels = np.array([0, 2, 1, 0, 3])
n_classes = 4
one_hot = (labels[:, np.newaxis] == np.arange(n_classes)).astype(int)
print("\nLabels    :", labels)
print("One-hot:\n", one_hot)

# ─── 5. Manual Linear Regression (OLS: β = (XᵀX)⁻¹Xᵀy) ─────────────────────

# Generate synthetic y = 3x + 2 + noise
x = np.linspace(0, 10, 50)
y = 3 * x + 2 + rng.normal(0, 1, 50)

# Design matrix with bias column
X = np.column_stack([np.ones(len(x)), x])   # (50, 2)
beta = np.linalg.inv(X.T @ X) @ X.T @ y
print(f"\nOLS Linear Regression on y = 3x + 2 + noise")
print(f"  Estimated intercept: {beta[0]:.4f}  (true: 2)")
print(f"  Estimated slope    : {beta[1]:.4f}  (true: 3)")

y_pred = X @ beta
ss_res = ((y - y_pred) ** 2).sum()
ss_tot = ((y - y.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot
print(f"  R² = {r2:.4f}")

# ─── 6. Convolution / Moving Average ─────────────────────────────────────────

signal = rng.normal(0, 1, 20)
window = 5
kernel = np.ones(window) / window
moving_avg = np.convolve(signal, kernel, mode='valid')
print(f"\nSignal length: {len(signal)}, window: {window}")
print(f"Moving average length: {len(moving_avg)}")
print("First 5 moving avg values:", moving_avg[:5].round(3))

# ─── 7. Batch Matrix Operations (3-D) ────────────────────────────────────────

# Batch of 10 matrices each (3,3) — common in ML (batch gradient computation)
batch = rng.random((10, 3, 3))
batch_T  = batch.transpose(0, 2, 1)          # transpose each matrix
batch_mm = batch @ batch_T                    # batch matmul  → (10,3,3)
print(f"\nBatch matmul shape: {batch_mm.shape}")
print("Trace of each batch result:", np.trace(batch_mm, axis1=1, axis2=2).round(3))
