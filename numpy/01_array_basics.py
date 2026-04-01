"""
NumPy Basics - Part 1: Array Creation and Properties
"""
import numpy as np

# ─── 1. Creating Arrays ───────────────────────────────────────────────────────

# From Python list
a = np.array([1, 2, 3, 4, 5])
print("1D array:", a)

# From nested list (2D)
b = np.array([[1, 2, 3], [4, 5, 6]])
print("2D array:\n", b)

# Common factory functions
print("\nzeros(3,4):\n",    np.zeros((3, 4)))
print("ones(2,3):\n",     np.ones((2, 3)))
print("full(2,3,7):\n",   np.full((2, 3), 7))
print("eye(3):\n",        np.eye(3))
print("arange(0,10,2):",  np.arange(0, 10, 2))
print("linspace(0,1,5):", np.linspace(0, 1, 5))

# Random arrays
rng = np.random.default_rng(42)          # reproducible
print("\nrandom uniform (3,3):\n", rng.random((3, 3)).round(3))
print("random integers (3,3) in [0,10):\n", rng.integers(0, 10, (3, 3)))

# ─── 2. Array Properties ─────────────────────────────────────────────────────

c = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
print("\nArray c:\n", c)
print("  shape  :", c.shape)       # (2, 3)
print("  ndim   :", c.ndim)        # 2
print("  size   :", c.size)        # 6  — total elements
print("  dtype  :", c.dtype)       # float32
print("  itemsize:", c.itemsize)   # bytes per element
print("  nbytes :", c.nbytes)      # total bytes

# ─── 3. dtype casting ────────────────────────────────────────────────────────

d = np.array([1.7, 2.9, 3.1])
print("\nOriginal float64:", d)
print("Cast to int32:   ", d.astype(np.int32))   # truncates, not rounds
print("Cast to bool:    ", d.astype(bool))
