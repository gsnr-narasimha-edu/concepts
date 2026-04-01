"""
NUMPY FOR ML - Part 7: Aggregations and Statistics
====================================================
Before feeding data into a model, we always EXPLORE and UNDERSTAND it first.
NumPy's aggregation functions are the core tools for this.

In ML this is called "Exploratory Data Analysis" (EDA).

Run this file:  python 07_aggregations_and_statistics.py
"""

import numpy as np

# A dataset: 8 students × 4 subjects
# Columns: [Math, English, Science, History]
rng = np.random.default_rng(seed=5)
X = rng.integers(40, 100, size=(8, 4)).astype(float)
subjects = ["Math", "English", "Science", "History"]

print("Dataset (8 students × 4 subjects):\n", X)
print()

# ──────────────────────────────────────────────
# 1. Global statistics
# ──────────────────────────────────────────────

print("=== Global Statistics ===")
print("Min   :", X.min())
print("Max   :", X.max())
print("Mean  :", X.mean().round(2))
print("Std   :", X.std().round(2))   # how spread out the scores are
print()

# ──────────────────────────────────────────────
# 2. Per-feature (column) statistics — most common in ML
# ──────────────────────────────────────────────
# axis=0 collapses rows → gives one value per COLUMN (per feature/subject)

print("=== Per-Subject Statistics (axis=0) ===")
for i, subj in enumerate(subjects):
    col = X[:, i]
    print(f"{subj:10s}  mean={col.mean():.1f}  std={col.std():.1f}  "
          f"min={col.min():.0f}  max={col.max():.0f}")
print()

# ──────────────────────────────────────────────
# 3. Per-sample (row) statistics
# ──────────────────────────────────────────────
# axis=1 collapses columns → gives one value per ROW (per student)

row_means = X.mean(axis=1)   # each student's average score
print("=== Per-Student Average ===")
for i, avg in enumerate(row_means):
    print(f"Student {i+1}: {avg:.1f}")
print()

# ──────────────────────────────────────────────
# 4. Sorting and ranking
# ──────────────────────────────────────────────

# Who scored the highest overall?
total_scores = X.sum(axis=1)         # total score per student
ranking = np.argsort(total_scores)[::-1]   # descending order
print("=== Student Rankings (by total score) ===")
for rank, student_idx in enumerate(ranking):
    print(f"  #{rank+1}: Student {student_idx+1}  total={total_scores[student_idx]:.0f}")
print()

# ──────────────────────────────────────────────
# 5. Finding outliers — values far from the mean
# ──────────────────────────────────────────────
# Rule of thumb: values more than 2 standard deviations from mean are outliers

col_mean = X.mean(axis=0)   # (4,)
col_std  = X.std(axis=0)    # (4,)

z_scores = (X - col_mean) / col_std   # how many std devs from mean (broadcasting)
print("Z-scores (how far each score is from subject mean):\n", z_scores.round(2))

outliers = np.abs(z_scores) > 1.5
print("\nOutlier positions (True = outlier):\n", outliers)
print("Outlier count per subject:", outliers.sum(axis=0))
print()

# ──────────────────────────────────────────────
# 6. Correlation — do two subjects move together?
# ──────────────────────────────────────────────
# If Math and Science are correlated: students good at Math tend to be good at Science

math    = X[:, 0]
science = X[:, 2]

# Pearson correlation:  +1 = perfect positive, 0 = no relation, -1 = opposite
corr_matrix = np.corrcoef(X.T)   # (4,4) correlation matrix of the 4 subjects

print("=== Correlation Matrix (Math, English, Science, History) ===")
print(np.round(corr_matrix, 2))
print()
print(f"Math ↔ Science correlation: {corr_matrix[0,2]:.2f}")
print(f"Math ↔ English correlation: {corr_matrix[0,1]:.2f}")

# ──────────────────────────────────────────────
# 7. Percentiles — understanding data distribution
# ──────────────────────────────────────────────
math_scores = X[:, 0]
print(f"\n=== Math Score Distribution ===")
print(f"25th percentile (Q1): {np.percentile(math_scores, 25):.1f}")
print(f"50th percentile (Q2, median): {np.percentile(math_scores, 50):.1f}")
print(f"75th percentile (Q3): {np.percentile(math_scores, 75):.1f}")
iqr = np.percentile(math_scores, 75) - np.percentile(math_scores, 25)
print(f"IQR (Q3-Q1): {iqr:.1f}  ← spread of the middle 50%")
