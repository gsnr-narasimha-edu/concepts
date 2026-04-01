"""
PYTORCH FOR ML - Part 9: Saving and Loading Models
====================================================
After training a model, you need to SAVE it so you can:
  - Use it later for predictions (deployment)
  - Resume training if interrupted
  - Share it with teammates

Two approaches:
  1. Save only the weights (state_dict)  → RECOMMENDED
  2. Save the entire model              → less portable

Run this file:  python 09_saving_and_loading_models.py
"""

import torch
import torch.nn as nn
import os

torch.manual_seed(42)

# ──────────────────────────────────────────────
# 1. Define and train a simple model
# ──────────────────────────────────────────────

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3, 8)
        self.fc2 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


# Quick training (same as file 07)
X = torch.rand(100, 3)
y = (X.sum(dim=1, keepdim=True) > 1.5).float()

model = SimpleModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()

for epoch in range(50):
    pred = model(X)
    loss = criterion(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f"Training done. Final loss: {loss.item():.4f}")
print()

# ──────────────────────────────────────────────
# 2. Save — state_dict (recommended)
# ──────────────────────────────────────────────
# state_dict = a dictionary of all parameter tensors {layer_name: weight_tensor}

save_path = "simple_model.pth"

torch.save(model.state_dict(), save_path)
print(f"Model weights saved to: {save_path}")

# Inspect what's inside state_dict
print("\nstate_dict keys and shapes:")
for name, param in model.state_dict().items():
    print(f"  {name:20s} → {list(param.shape)}")
print()

# ──────────────────────────────────────────────
# 3. Load — state_dict
# ──────────────────────────────────────────────
# You must first create the model architecture, THEN load the weights into it

loaded_model = SimpleModel()              # same architecture
loaded_model.load_state_dict(torch.load(save_path, weights_only=True))
loaded_model.eval()                       # set to eval mode for inference

print("Model loaded successfully from:", save_path)

# Verify predictions match
with torch.no_grad():
    original_preds = torch.sigmoid(model(X[:5]))
    loaded_preds   = torch.sigmoid(loaded_model(X[:5]))

print("\nOriginal model predictions:", original_preds.round(decimals=4).squeeze().tolist())
print("Loaded   model predictions:", loaded_preds.round(decimals=4).squeeze().tolist())
print("Predictions match:", torch.allclose(original_preds, loaded_preds))
print()

# ──────────────────────────────────────────────
# 4. Save checkpoint — to resume training later
# ──────────────────────────────────────────────
# Save not just weights, but also optimizer state and epoch number

checkpoint = {
    "epoch"           : 50,
    "model_state"     : model.state_dict(),
    "optimizer_state" : optimizer.state_dict(),
    "loss"            : loss.item(),
}

checkpoint_path = "checkpoint.pth"
torch.save(checkpoint, checkpoint_path)
print(f"Checkpoint saved to: {checkpoint_path}")

# ──────────────────────────────────────────────
# 5. Resume from checkpoint
# ──────────────────────────────────────────────

ckpt          = torch.load(checkpoint_path, weights_only=False)
resume_model  = SimpleModel()
resume_opt    = torch.optim.Adam(resume_model.parameters(), lr=0.01)

resume_model.load_state_dict(ckpt["model_state"])
resume_opt.load_state_dict(ckpt["optimizer_state"])
start_epoch   = ckpt["epoch"]
resumed_loss  = ckpt["loss"]

print(f"\nResumed from epoch {start_epoch}, loss was {resumed_loss:.4f}")
print("Continue training from epoch", start_epoch + 1)
print()

# ──────────────────────────────────────────────
# 6. Cleanup saved files
# ──────────────────────────────────────────────

os.remove(save_path)
os.remove(checkpoint_path)
print("Cleaned up saved files.")
print()

# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────
print("=== Summary: When to use each approach ===")
print("state_dict only → production, sharing, deployment")
print("checkpoint      → long training runs, resuming after interruption")
print("Never save the whole model with torch.save(model) if sharing across projects")
