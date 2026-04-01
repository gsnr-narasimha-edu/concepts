"""
NumPy Basics - Part 2: Indexing, Slicing, and Fancy Indexing
"""
import numpy as np

arr = np.array([[10, 20, 30, 40],
                [50, 60, 70, 80],
                [90,100,110,120]])

# ─── 1. Basic Indexing ────────────────────────────────────────────────────────

print("arr[0]    :", arr[0])          # first row → [10 20 30 40]
print("arr[1,2]  :", arr[1, 2])       # row 1, col 2 → 70
print("arr[-1,-1]:", arr[-1, -1])     # last element → 120

# ─── 2. Slicing  [start:stop:step] ───────────────────────────────────────────

print("\nFirst 2 rows:\n",         arr[:2])
print("Last 2 cols:\n",           arr[:, -2:])
print("Every other row & col:\n", arr[::2, ::2])
print("Sub-matrix rows 0-1, cols 1-2:\n", arr[0:2, 1:3])

# ─── 3. Boolean (Mask) Indexing ──────────────────────────────────────────────

mask = arr > 60
print("\nMask (arr > 60):\n", mask)
print("Values where mask is True:", arr[mask])   # 1-D result

# In-place modification via mask
arr2 = arr.copy()
arr2[arr2 > 100] = 0
print("\nSet values > 100 to 0:\n", arr2)

# ─── 4. Fancy (Integer Array) Indexing ───────────────────────────────────────

rows = np.array([0, 2])
cols = np.array([1, 3])
print("\nFancy index arr[[0,2],[1,3]]:", arr[rows, cols])  # [20, 120]

# Select specific rows
print("Rows 0 and 2:\n", arr[[0, 2]])

# ─── 5. np.where ─────────────────────────────────────────────────────────────

result = np.where(arr > 60, arr, -1)   # if condition → arr, else -1
print("\nnp.where(arr>60, arr, -1):\n", result)
