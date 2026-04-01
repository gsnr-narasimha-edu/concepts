"""
NumPy Basics - Part 4: Element-wise Operations and Broadcasting
"""
import numpy as np

# ─── 1. Element-wise Arithmetic ───────────────────────────────────────────────

a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

print("a + b  :", a + b)
print("a - b  :", a - b)
print("a * b  :", a * b)
print("a / b  :", a / b)       # true division → float
print("a // b :", a // b)      # floor division
print("a % b  :", a % b)       # modulo
print("a ** 2 :", a ** 2)      # power
print("np.sqrt(b):", np.sqrt(b))

# ─── 2. Universal Functions (ufuncs) ─────────────────────────────────────────

x = np.linspace(0, np.pi, 5)
print("\nlinspace 0→π :", x.round(4))
print("sin         :", np.sin(x).round(4))
print("cos         :", np.cos(x).round(4))
print("exp         :", np.exp(np.array([0, 1, 2])))
print("log         :", np.log(np.array([1, np.e, np.e**2])))
print("abs         :", np.abs(np.array([-3, -1, 0, 2])))

# ─── 3. Broadcasting Rules ───────────────────────────────────────────────────
#
# NumPy stretches dimensions that are 1 (or missing) to match the other array.
# Rule: shapes align from the right; each dim must be equal OR one of them is 1.

m = np.array([[1, 2, 3],
              [4, 5, 6]])        # shape (2, 3)
row_vec = np.array([10, 20, 30]) # shape    (3,) → treated as (1,3) → (2,3)
col_vec = np.array([[100],
                    [200]])       # shape (2, 1) → (2,3)

print("\nm =\n", m)
print("m + row_vec:\n", m + row_vec)   # adds [10,20,30] to every row
print("m + col_vec:\n", m + col_vec)   # adds [[100],[200]] to every col
print("row_vec + col_vec:\n", row_vec + col_vec)  # outer-sum  (2,3)

# Practical: normalize each row to [0,1]
rng = np.random.default_rng(0)
data = rng.integers(1, 10, (3, 4)).astype(float)
row_min = data.min(axis=1, keepdims=True)   # (3,1)
row_max = data.max(axis=1, keepdims=True)   # (3,1)
normalized = (data - row_min) / (row_max - row_min)
print("\ndata:\n", data)
print("row-normalized:\n", normalized.round(3))

# ─── 4. Comparison Operators ─────────────────────────────────────────────────

arr = np.array([3, 7, 1, 9, 4])
print("\narr         :", arr)
print("arr > 4     :", arr > 4)
print("arr == 3    :", arr == 3)
print("any > 8     :", np.any(arr > 8))
print("all > 0     :", np.all(arr > 0))
