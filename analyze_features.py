import pandas as pd
import numpy as np

df = pd.read_csv("data/veremi_final_dataset/veremi_sender_features.csv")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print()

# Numeric columns only
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
non_feature = ["sender_id", "attack_type", "label"]
feat_cols = [c for c in num_cols if c not in non_feature]

# Check zero-variance
print("=== ZERO/LOW VARIANCE FEATURES ===")
for c in feat_cols:
    if df[c].std() < 0.001:
        print(f"  ZERO: {c} = {df[c].unique()[:5]}")
print()

# Feature separation between benign and attack
benign = df[df["label"] == 0]
attack = df[df["label"] == 1]

print("=== BENIGN vs ATTACK COMPARISON ===")
print(f"  Benign: {len(benign)}, Attack: {len(attack)}")
print()
print(f"  {'Feature':35s} {'Benign Mean':>12s} {'Attack Mean':>12s} {'Sep(std)':>10s}")
print("  " + "-" * 75)

useful_features = []
for c in feat_cols:
    b_mean = benign[c].mean()
    a_mean = attack[c].mean()
    pooled_std = df[c].std()
    if pooled_std > 0.001:
        sep = abs(a_mean - b_mean) / pooled_std
    else:
        sep = 0
    marker = " ***" if sep > 0.3 else ""
    print(f"  {c:35s} {b_mean:12.4f} {a_mean:12.4f} {sep:10.3f}{marker}")
    if sep > 0.1:
        useful_features.append(c)

print(f"\n  Useful features (sep > 0.1): {len(useful_features)}/{len(feat_cols)}")
print(f"  Features: {useful_features}")

# Attack type distribution
print(f"\n=== ATTACK TYPE BREAKDOWN ===")
for at in sorted(df["attack_type"].unique()):
    subset = df[df["attack_type"] == at]
    print(f"  Type {at:2d}: {len(subset):3d} senders")
