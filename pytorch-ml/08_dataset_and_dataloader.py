"""
PYTORCH FOR ML - Part 8: Dataset and DataLoader
=================================================
In real ML projects, datasets can be millions of samples —
too large to fit into memory or train on all at once.

PyTorch solves this with:
  - Dataset    → wraps your data, tells PyTorch how to access one sample
  - DataLoader → automatically batches, shuffles, and loads data in parallel

Why mini-batch training?
  - More stable gradient updates than updating on one sample at a time
  - More efficient than loading all data at once
  - Standard practice in all deep learning

Run this file:  python 08_dataset_and_dataloader.py
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

torch.manual_seed(42)

# ──────────────────────────────────────────────
# 1. Create a custom Dataset class
# ──────────────────────────────────────────────
# Every Dataset must implement:
#   __len__     → how many samples are in the dataset
#   __getitem__ → return one sample by index

class StudentDataset(Dataset):
    """
    Dataset of students: features = exam scores, label = pass/fail.
    In real projects this would load from a CSV file or database.
    """

    def __init__(self, n_samples=200):
        # Generate synthetic data
        rng = torch.Generator().manual_seed(99)
        self.X = torch.rand(n_samples, 3, generator=rng) * 100   # 3 exam scores (0-100)

        # Simple rule: pass if average score > 60
        avg_score    = self.X.mean(dim=1)
        self.y       = (avg_score > 60).float().unsqueeze(1)      # (n,1) float for BCELoss

    def __len__(self):
        return len(self.X)           # total number of samples

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]   # return ONE (features, label) pair


# Create dataset
dataset = StudentDataset(n_samples=200)
print(f"Dataset size        : {len(dataset)} samples")
print(f"One sample features : {dataset[0][0].round(decimals=2)}")
print(f"One sample label    : {dataset[0][1].item()}")
print()

# ──────────────────────────────────────────────
# 2. Split into train / validation / test
# ──────────────────────────────────────────────
# Validation set: used during training to monitor if model is overfitting

n_train = int(0.7 * len(dataset))    # 70% train
n_val   = int(0.15 * len(dataset))   # 15% validation
n_test  = len(dataset) - n_train - n_val   # 15% test

train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test])
print(f"Train : {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")
print()

# ──────────────────────────────────────────────
# 3. DataLoader — automatic batching and shuffling
# ──────────────────────────────────────────────

train_loader = DataLoader(
    train_set,
    batch_size=32,      # process 32 samples at a time
    shuffle=True,       # shuffle order every epoch (prevents memorizing order)
)

val_loader = DataLoader(val_set,  batch_size=32, shuffle=False)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

print(f"Train batches: {len(train_loader)}  (32 samples each)")
print()

# Peek at one batch
X_batch, y_batch = next(iter(train_loader))
print(f"Batch X shape: {X_batch.shape}")    # (32, 3)
print(f"Batch y shape: {y_batch.shape}")    # (32, 1)
print(f"First 3 labels: {y_batch[:3].squeeze().tolist()}")
print()

# ──────────────────────────────────────────────
# 4. Define the model
# ──────────────────────────────────────────────

class PassFailPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            # No sigmoid here! BCEWithLogitsLoss applies it internally (safer)
        )

    def forward(self, x):
        return self.net(x)


model     = PassFailPredictor()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# ──────────────────────────────────────────────
# 5. Full training loop with validation
# ──────────────────────────────────────────────

def accuracy(logits, y_true):
    """Fraction of correct predictions."""
    predicted = (torch.sigmoid(logits) > 0.5).float()
    return (predicted == y_true).float().mean().item()


print("=== Training ===")
print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>8} | {'Val Acc':>7}")
print("-" * 42)

for epoch in range(1, 21):   # 20 epochs

    # ── Training phase ──────────────────────────────────────────────────
    model.train()
    train_loss = 0.0

    for X_b, y_b in train_loader:        # iterate over mini-batches
        logits = model(X_b)               # forward
        loss   = criterion(logits, y_b)   # loss

        optimizer.zero_grad()             # zero grads
        loss.backward()                   # backward
        optimizer.step()                  # update

        train_loss += loss.item() * len(X_b)   # accumulate weighted loss

    train_loss /= len(train_set)          # average loss per sample

    # ── Validation phase ────────────────────────────────────────────────
    model.eval()
    val_loss = 0.0
    val_acc  = 0.0

    with torch.no_grad():
        for X_b, y_b in val_loader:
            logits    = model(X_b)
            val_loss += criterion(logits, y_b).item() * len(X_b)
            val_acc  += accuracy(logits, y_b) * len(X_b)

    val_loss /= len(val_set)
    val_acc  /= len(val_set)

    if epoch % 4 == 0 or epoch == 1:
        print(f"{epoch:>6} | {train_loss:>10.4f} | {val_loss:>8.4f} | {val_acc:>6.1%}")

print()

# ──────────────────────────────────────────────
# 6. Evaluate on test set
# ──────────────────────────────────────────────

model.eval()
test_loss = 0.0
test_acc  = 0.0

with torch.no_grad():
    for X_b, y_b in test_loader:
        logits    = model(X_b)
        test_loss += criterion(logits, y_b).item() * len(X_b)
        test_acc  += accuracy(logits, y_b) * len(X_b)

test_loss /= len(test_set)
test_acc  /= len(test_set)

print("=== Final Test Results ===")
print(f"Test Loss    : {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.1%}")
