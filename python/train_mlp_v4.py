# ==============================================================================
# TRAIN MLP v4: 32 features, K=1,2,3,4
# Run AFTER retrain_v4.R
# ==============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

print("Loading training data...")
X_tr = pd.read_csv("temp_X_tr.csv").values
y_tr = pd.read_csv("temp_y_tr.csv").values.flatten() - 1
X_val = pd.read_csv("temp_X_val.csv").values
y_val = pd.read_csv("temp_y_val.csv").values.flatten() - 1

print(f"  Training: {len(X_tr)} samples, {X_tr.shape[1]} features")
print(f"  Validation: {len(X_val)} samples")
print(f"  Classes: {np.unique(y_tr)}")

scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_val_scaled = scaler.transform(X_val)

X_tr_t = torch.tensor(X_tr_scaled, dtype=torch.float32)
y_tr_t = torch.tensor(y_tr, dtype=torch.long)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)

# Wider hidden layers for 32 features
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 4)
        )
    def forward(self, x):
        return self.net(x)

model = MLP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

# Cosine annealing scheduler
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

print("\nTraining...")
best_acc = 0
patience = 0
max_patience = 30

for epoch in range(200):
    model.train()
    perm = torch.randperm(len(X_tr_t))
    epoch_loss = 0
    n_batches = 0
    
    for i in range(0, len(X_tr_t), 256):
        idx = perm[i:i+256]
        optimizer.zero_grad()
        loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    
    scheduler.step()
    
    model.eval()
    with torch.no_grad():
        pred = model(X_val_t).argmax(1)
        acc = (pred == y_val_t).float().mean().item()
    
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "mlp_best_v4.pt")
        patience = 0
    else:
        patience += 1
    
    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1}: loss={epoch_loss/n_batches:.4f}, "
              f"val_acc={acc*100:.1f}%, best={best_acc*100:.1f}%, "
              f"lr={scheduler.get_last_lr()[0]:.6f}")
    
    if patience >= max_patience:
        print(f"  Early stopping at epoch {epoch+1}")
        break

print(f"\nBest Validation Accuracy: {best_acc*100:.1f}%")

with open("mlp_scaler_v4.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("Saved: mlp_best_v4.pt, mlp_scaler_v4.pkl")

# ======================================================================
# TEST
# ======================================================================
print("\n" + "=" * 60)
print("TESTING MLP v4")
print("=" * 60)

model.load_state_dict(torch.load("mlp_best_v4.pt", map_location="cpu",
                                  weights_only=True))
model.eval()

test_df = pd.read_csv("results_v4/all_test_stats_v4.csv")
stat_cols = list(test_df.columns[3:35])  # 32 features

results = []
for cond_name in test_df['condition'].unique():
    subset = test_df[test_df['condition'] == cond_name]
    true_K = int(subset['true_K'].iloc[0])
    
    X = subset[stat_cols].values
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        logits = model(X_tensor)
        preds = logits.argmax(1).numpy() + 1
    
    acc = np.mean(preds == true_K) * 100
    pred_counts = {f"mlp_pred_K{k}": int(np.sum(preds == k)) for k in range(1, 5)}
    
    results.append({
        "condition": cond_name, "true_K": true_K,
        "mlp_accuracy": round(acc, 1), **pred_counts
    })
    
    print(f"  {cond_name:20s}: MLP={acc:3.0f}%  "
          f"[K1={pred_counts['mlp_pred_K1']}, K2={pred_counts['mlp_pred_K2']}, "
          f"K3={pred_counts['mlp_pred_K3']}, K4={pred_counts['mlp_pred_K4']}]")

results_df = pd.DataFrame(results)
results_df.to_csv("results_v4/mlp_results_v4.csv", index=False)
print("\nSaved: results_v4/mlp_results_v4.csv")
