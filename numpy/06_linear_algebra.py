"""
NumPy Basics - Part 6: Linear Algebra
"""
import numpy as np

A = np.array([[1, 2],
              [3, 4]], dtype=float)
B = np.array([[5, 6],
              [7, 8]], dtype=float)

# ─── 1. Matrix Multiplication ─────────────────────────────────────────────────

print("A:\n", A)
print("B:\n", B)
print("\nA @ B (matmul):\n",   A @ B)         # preferred operator
print("np.dot(A,B):\n",       np.dot(A, B))
print("np.matmul(A,B):\n",    np.matmul(A, B))

# Element-wise vs matrix product
print("\nA * B (element-wise):\n", A * B)

# ─── 2. Determinant, Inverse, Trace ──────────────────────────────────────────

print("\ndet(A)  :", np.linalg.det(A))      # ad - bc = 4-6 = -2
print("trace(A):", np.trace(A))             # sum of diagonal
print("inv(A):\n", np.linalg.inv(A))

# Verify: A @ inv(A) ≈ Identity
print("A @ inv(A):\n", (A @ np.linalg.inv(A)).round(10))

# ─── 3. Solving Linear Systems: Ax = b ───────────────────────────────────────
# 2x + y = 5
# x + 3y = 10

A_sys = np.array([[2, 1], [1, 3]], dtype=float)
b_sys = np.array([5, 10], dtype=float)
x = np.linalg.solve(A_sys, b_sys)
print("\nSolving 2x+y=5, x+3y=10")
print("x =", x)                             # [1. 3.]
print("Verify A@x:", A_sys @ x)             # [5. 10.]

# ─── 4. Eigenvalues and Eigenvectors ─────────────────────────────────────────

vals, vecs = np.linalg.eig(A)
print("\nEigenvalues :", vals)
print("Eigenvectors:\n", vecs)
# Verify: A @ v = λ * v
for i in range(len(vals)):
    lhs = A @ vecs[:, i]
    rhs = vals[i] * vecs[:, i]
    print(f"  A@v{i}={lhs.round(6)}, λ*v{i}={rhs.round(6)}, match={np.allclose(lhs,rhs)}")

# ─── 5. Singular Value Decomposition (SVD) ───────────────────────────────────

M = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=float)
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print("\nM:\n", M)
print("U shape:", U.shape, "\nU:\n", U.round(4))
print("Singular values:", s.round(4))
print("Vt shape:", Vt.shape, "\nVt:\n", Vt.round(4))

# Reconstruct: U @ diag(s) @ Vt ≈ M
reconstructed = U @ np.diag(s) @ Vt
print("Reconstructed:\n", reconstructed.round(6))

# ─── 6. Norms ─────────────────────────────────────────────────────────────────

v = np.array([3.0, 4.0])
print("\nL2 norm of [3,4]:", np.linalg.norm(v))         # 5.0
print("L1 norm of [3,4]:", np.linalg.norm(v, ord=1))   # 7.0
print("Frobenius norm of A:", np.linalg.norm(A))
