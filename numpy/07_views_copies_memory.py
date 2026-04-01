"""
NumPy Basics - Part 7: Views vs Copies and Memory Layout
A critical concept to avoid subtle bugs.
"""
import numpy as np

# ─── 1. View vs Copy ─────────────────────────────────────────────────────────
#
# Slicing → VIEW  (shares memory, changes propagate)
# .copy() → COPY  (independent)

original = np.array([1, 2, 3, 4, 5])

view = original[1:4]        # view, NOT a copy
copy = original[1:4].copy() # explicit copy

print("original:", original)
print("view    :", view)
print("copy    :", copy)

view[0] = 99                # modifies original too!
print("\nAfter view[0]=99:")
print("original:", original)  # [1, 99, 3, 4, 5]
print("view    :", view)       # [99,  3, 4]
print("copy    :", copy)       # [2, 3, 4]  — unchanged

# Check whether two arrays share memory
print("\nshares memory (original, view):", np.shares_memory(original, view))
print("shares memory (original, copy):", np.shares_memory(original, copy))
print("view.base is original:", view.base is original)

# ─── 2. When fancy indexing always copies ─────────────────────────────────────

arr = np.arange(10)
idx = np.array([1, 3, 5])
fi = arr[idx]              # fancy index → always a copy
fi[0] = 999
print("\nAfter modifying fancy-indexed result, arr unchanged:", arr)

# ─── 3. Reshape: view when possible ──────────────────────────────────────────

a = np.arange(6)
r = a.reshape(2, 3)
print("\na :", a)
print("r :\n", r)
print("shares memory (a, r):", np.shares_memory(a, r))
r[0, 0] = 100
print("a after r[0,0]=100:", a)  # a[0] also becomes 100

# ─── 4. C-order vs Fortran-order ─────────────────────────────────────────────
#
# C-order (row-major, default): last axis changes fastest — rows stored contiguously
# F-order (col-major):          first axis changes fastest — cols stored contiguously

c_arr = np.array([[1, 2, 3], [4, 5, 6]], order='C')
f_arr = np.array([[1, 2, 3], [4, 5, 6]], order='F')

print("\nC-order flags:", c_arr.flags['C_CONTIGUOUS'], c_arr.flags['F_CONTIGUOUS'])
print("F-order flags:", f_arr.flags['C_CONTIGUOUS'], f_arr.flags['F_CONTIGUOUS'])

# Performance tip: iterate/operate along axis that is contiguous in memory
import time

big = np.random.rand(3000, 3000)
t0 = time.perf_counter(); _ = big.sum(axis=1); t1 = time.perf_counter()
print(f"\nsum axis=1 (row sum, C-contiguous): {(t1-t0)*1e3:.2f} ms")
t0 = time.perf_counter(); _ = big.sum(axis=0); t1 = time.perf_counter()
print(f"sum axis=0 (col sum, C-contiguous): {(t1-t0)*1e3:.2f} ms")
# axis=1 is typically faster for C-order arrays

# ─── 5. np.ascontiguousarray ─────────────────────────────────────────────────

sliced = big[::2, ::2]    # non-contiguous view
print("\nsliced is C-contiguous:", sliced.flags['C_CONTIGUOUS'])
cont   = np.ascontiguousarray(sliced)
print("after ascontiguousarray:", cont.flags['C_CONTIGUOUS'])
