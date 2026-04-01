"""
NumPy Basics - Part 3: Reshaping, Stacking, and Splitting
"""
import numpy as np

a = np.arange(1, 13)   # [1 .. 12]
print("Original 1D:", a)

# ─── 1. Reshape ───────────────────────────────────────────────────────────────

b = a.reshape(3, 4)
print("\nreshaped (3,4):\n", b)

c = a.reshape(2, 2, 3)
print("\nreshaped (2,2,3):\n", c)

# -1 lets NumPy infer one dimension
print("\nreshape(-1,4):\n", a.reshape(-1, 4))  # same as (3,4)
print("reshape(4,-1):\n", a.reshape(4, -1))   # (4,3)

# ─── 2. Flatten vs Ravel ──────────────────────────────────────────────────────

print("\nflatten (copy):", b.flatten())
print("ravel   (view):", b.ravel())   # no copy when possible

# ─── 3. Transpose ─────────────────────────────────────────────────────────────

print("\nb.T (transpose):\n", b.T)
print("np.transpose(b):\n", np.transpose(b))

# For 3-D: specify axes order
print("c.transpose(1,0,2):\n", c.transpose(1, 0, 2))

# ─── 4. Adding / Removing Axes ───────────────────────────────────────────────

x = np.array([1, 2, 3])              # shape (3,)
print("\nx shape:", x.shape)
print("x[np.newaxis,:] shape:", x[np.newaxis, :].shape)   # (1,3) row vector
print("x[:,np.newaxis] shape:", x[:, np.newaxis].shape)   # (3,1) col vector
print("np.expand_dims(x,0):", np.expand_dims(x, 0).shape)
print("np.squeeze shape:",    np.squeeze(x[np.newaxis, :]).shape)  # back to (3,)

# ─── 5. Stacking ──────────────────────────────────────────────────────────────

p = np.array([1, 2, 3])
q = np.array([4, 5, 6])

print("\nnp.vstack:\n", np.vstack([p, q]))      # (2,3) — stack as rows
print("np.hstack:", np.hstack([p, q]))           # (6,)  — concat along axis 1
print("np.stack axis=0:\n", np.stack([p, q], axis=0))   # (2,3)
print("np.stack axis=1:\n", np.stack([p, q], axis=1))   # (3,2)

# ─── 6. Splitting ─────────────────────────────────────────────────────────────

m = np.arange(1, 13).reshape(4, 3)
parts = np.vsplit(m, 2)               # split into 2 equal row-chunks
print("\nvsplit into 2:")
for i, part in enumerate(parts):
    print(f"  part {i}:\n{part}")

cols = np.hsplit(m, 3)                # split into 3 equal col-chunks
print("hsplit into 3:", [c.ravel() for c in cols])
