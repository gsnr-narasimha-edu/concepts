"""
NumPy Basics - Part 5: Aggregations and Statistics
"""
import numpy as np

rng = np.random.default_rng(42)
data = rng.integers(1, 101, (4, 5))   # 4 rows × 5 cols, values in [1,100]
print("data:\n", data)

# ─── 1. Global Aggregations ───────────────────────────────────────────────────

print("\n--- Global ---")
print("sum   :", data.sum())
print("min   :", data.min())
print("max   :", data.max())
print("mean  :", data.mean().round(2))
print("std   :", data.std().round(2))
print("var   :", data.var().round(2))
print("median:", np.median(data))

# ─── 2. Axis-wise Aggregations ───────────────────────────────────────────────
#  axis=0 → collapse rows   (result shape: (n_cols,))
#  axis=1 → collapse cols   (result shape: (n_rows,))

print("\n--- axis=0 (per column) ---")
print("sum  :", data.sum(axis=0))
print("mean :", data.mean(axis=0).round(2))
print("max  :", data.max(axis=0))

print("\n--- axis=1 (per row) ---")
print("sum  :", data.sum(axis=1))
print("mean :", data.mean(axis=1).round(2))
print("min  :", data.min(axis=1))

# keepdims=True preserves shape for broadcasting
row_means = data.mean(axis=1, keepdims=True)   # (4,1)
print("\nrow_means shape:", row_means.shape)
print("data - row_means (mean-centered):\n", (data - row_means).round(2))

# ─── 3. Sorting and Arg functions ────────────────────────────────────────────

flat = rng.integers(1, 20, 8)
print("\nflat:", flat)
print("sorted        :", np.sort(flat))
print("argsort       :", np.argsort(flat))    # indices that sort the array
print("argmin        :", np.argmin(flat), "→ value", flat[np.argmin(flat)])
print("argmax        :", np.argmax(flat), "→ value", flat[np.argmax(flat)])

# Top-3 largest values (using argpartition — O(n) vs sort's O(n log n))
top3_idx = np.argpartition(flat, -3)[-3:]
print("top-3 values  :", np.sort(flat[top3_idx])[::-1])

# ─── 4. Cumulative Operations ─────────────────────────────────────────────────

x = np.array([1, 2, 3, 4, 5])
print("\ncumsum  :", np.cumsum(x))    # running total
print("cumprod :", np.cumprod(x))    # running product
print("diff    :", np.diff(x))       # consecutive differences

# ─── 5. Percentile & Quantile ────────────────────────────────────────────────

print("\npercentile 25/50/75:", np.percentile(data, [25, 50, 75]))
print("quantile   0.1/0.9 :", np.quantile(data, [0.1, 0.9]))
