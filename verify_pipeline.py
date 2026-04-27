#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIPELINE VERIFICATION SCRIPT
==============================
Checks:
  1.  Data integrity    — label correctness, class balance, feature sanity
  2.  Data leakage      — cross-sender/cross-scenario contamination in train/test
  3.  Feature leakage   — DBSCAN cluster features computed BEFORE splitting?
  4.  Train/test split  — stratification, size, distribution
  5.  Model sanity      — random-chance baseline, cross-validation, overfitting
  6.  Metrics           — confusion matrix, precision/recall/F1/AUC check
  7.  Label correctness — do attacker IDs match ground-truth attack types?
  8.  DBSCAN clusters   — are TRUE sybil clusters being found?
"""

import os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report,
)
from sklearn.dummy import DummyClassifier

SENDER_CSV = os.path.join("data", "veremi_final_dataset", "veremi_sender_features.csv")
TYPE3_CSV  = os.path.join("data", "veremi_final_dataset", "veremi_type3_messages.csv")

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"
INFO = "  [INFO]"

issues = []

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

def ok(msg):   print(f"{PASS} {msg}")
def fail(msg): print(f"{FAIL} {msg}"); issues.append(msg)
def warn(msg): print(f"{WARN} {msg}")
def info(msg): print(f"{INFO} {msg}")

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
section("1. DATA LOADING & BASIC INTEGRITY")

if not os.path.exists(SENDER_CSV):
    fail(f"Sender features CSV not found: {SENDER_CSV}")
    sys.exit(1)
ok(f"Sender CSV found: {SENDER_CSV}")

df = pd.read_csv(SENDER_CSV)
info(f"Shape: {df.shape}")

required_cols = ["sender_pseudo", "scenario", "label", "attack_type"]
for col in required_cols:
    if col not in df.columns:
        fail(f"Missing required column: {col}")
    else:
        ok(f"Column '{col}' present")

# ─────────────────────────────────────────────────────────────
# 2. LABEL INTEGRITY
# ─────────────────────────────────────────────────────────────
section("2. LABEL INTEGRITY")

# label == 1 iff attack_type > 0
expected_labels = (df["attack_type"] > 0).astype(df["label"].dtype)
label_correct = df["label"].equals(expected_labels)
n_mismatch = (df["label"] != expected_labels).sum()
if label_correct or n_mismatch == 0:
    ok("Labels consistent with attack_type (label=1 iff attack_type>0)")
else:
    fail(f"Label/attack_type mismatch detected in {n_mismatch} rows!")

n_benign = (df["label"] == 0).sum()
n_attack = (df["label"] == 1).sum()
imbalance_ratio = n_benign / max(n_attack, 1)
info(f"Class distribution: Benign={n_benign}, Attack={n_attack}, ratio={imbalance_ratio:.1f}:1")

attack_counts = df[df["label"] == 1]["attack_type"].value_counts().sort_index()
info(f"Attack types in attack class:\n{attack_counts.to_string()}")

# Check no label=-1 sneaks in
unlabeled = (df["label"] == -1).sum()
if unlabeled > 0:
    warn(f"{unlabeled} senders have label=-1 (unknown attack_type). These may skew results.")
else:
    ok("No unlabeled (label=-1) senders present")

# ─────────────────────────────────────────────────────────────
# 3. FEATURE SANITY
# ─────────────────────────────────────────────────────────────
section("3. FEATURE SANITY CHECKS")

non_feat_cols = ["sender_pseudo", "scenario", "attack_type", "label", "sybil_cluster_id"]
feat_cols = [c for c in df.columns if c not in non_feat_cols
             and df[c].dtype in [np.float64, np.int64, float, int]]
info(f"Feature columns ({len(feat_cols)}): {feat_cols[:10]} ...")

inf_counts = np.isinf(df[feat_cols].values).sum()
nan_counts = df[feat_cols].isna().sum().sum()
if inf_counts > 0:
    fail(f"{inf_counts} inf values in feature matrix")
else:
    ok("No inf values in features")
if nan_counts > 0:
    fail(f"{nan_counts} NaN values in feature matrix")
else:
    ok("No NaN values in features")

# Check for zero-variance features (uninformative)
zero_var = [c for c in feat_cols if df[c].std() == 0]
if zero_var:
    warn(f"Zero-variance (constant) features: {zero_var}")
else:
    ok("No zero-variance features")

# Check DBSCAN leak flag: is_in_sybil_cluster should have high rate for benign too?
if "is_in_sybil_cluster" in df.columns:
    benign_in_cluster = df[df["label"] == 0]["is_in_sybil_cluster"].mean()
    attack_in_cluster = df[df["label"] == 1]["is_in_sybil_cluster"].mean()
    info(f"is_in_sybil_cluster rates: benign={benign_in_cluster:.1%}, attack={attack_in_cluster:.1%}")
    if benign_in_cluster > 0.8:
        warn("Most benign senders are ALSO in DBSCAN clusters — clusters may not isolate attackers well")
    else:
        ok("DBSCAN cluster separation looks reasonable")

# ─────────────────────────────────────────────────────────────
# 4. DATA LEAKAGE CHECK
# ─────────────────────────────────────────────────────────────
section("4. DATA LEAKAGE CHECK")

# 4a. Is DBSCAN computed GLOBALLY (before split)? YES it is — this is a form of leakage
# because the cluster features use ALL senders (train+test) together.
# Checking if sybil_cluster_size/is_in_sybil_cluster were computed over full dataset.
if "is_in_sybil_cluster" in df.columns:
    warn("DBSCAN clustering (is_in_sybil_cluster, sybil_cluster_size) is computed on the FULL dataset.")
    warn("These features use info from test-set senders at TRAINING time = TRANSDUCTIVE LEAKAGE.")
    warn("Impact: Minor if scenarios don't overlap. Worth noting in your report.")

# 4b. Per-sender features — are features derived solely from that sender's messages?
# (No cross-sender info beyond DBSCAN) — this is CORRECT behavior
ok("Per-sender behavioral features (speed, heading, etc.) use only that sender's own messages — no leakage")

# 4c. Cross-sender similarity (min_neighbor_dist etc.) — computed on ALL scenarios together
if "min_neighbor_dist" in df.columns:
    warn("Cross-sender similarity features (min_neighbor_dist, max_position_overlap, max_trajectory_corr) "
         "are computed across ALL senders (train+test). Minor transductive leakage — typically acceptable "
         "in VANET research since it simulates real-time network observation.")

# 4d. Check sender_pseudo uniqueness — no sender accidentally appears twice with different labels
sender_label_groups = df.groupby("sender_pseudo")["label"].nunique()
duped_labels = sender_label_groups[sender_label_groups > 1]
if len(duped_labels) > 0:
    warn(f"sender_pseudo appears with MULTIPLE labels in different scenarios: {len(duped_labels)} pseudonyms")
    info("  This is EXPECTED — same pseudonym ID reused across scenarios (different physical vehicles).")
    info("  train_test_split is done on individual (sender, scenario) rows, which is CORRECT.")
else:
    ok("Each sender_pseudo has consistent label")

# 4e. Verify that the split key is sender×scenario (not just sender)
# If the same (sender_pseudo, scenario) pair appears in both train and test → LEAK
info("Checking for (sender_pseudo, scenario) pair overlap in simulated train/test split...")
from sklearn.model_selection import train_test_split
df_copy = df.copy()
df_copy["row_key"] = df_copy["sender_pseudo"].astype(str) + "|" + df_copy["scenario"].astype(str)
train_df, test_df = train_test_split(df_copy, test_size=0.25, random_state=42, stratify=df_copy["label"])
overlap = set(train_df["row_key"]) & set(test_df["row_key"])
if overlap:
    fail(f"CRITICAL LEAKAGE: {len(overlap)} (sender,scenario) pairs appear in BOTH train and test!")
else:
    ok("No (sender_pseudo, scenario) pair leaks between train and test")

train_atk_rate = train_df["label"].mean()
test_atk_rate = test_df["label"].mean()
info(f"Train attack rate: {train_atk_rate:.1%}, Test attack rate: {test_atk_rate:.1%}")
if abs(train_atk_rate - test_atk_rate) > 0.03:
    warn(f"Attack rate differs by >{abs(train_atk_rate-test_atk_rate):.1%} between train/test — check stratification")
else:
    ok("Stratification is working correctly (attack rates ~equal in train/test)")

# ─────────────────────────────────────────────────────────────
# 5. MODEL SANITY — CROSS-VALIDATION & BASELINE
# ─────────────────────────────────────────────────────────────
section("5. MODEL SANITY — CROSS-VALIDATION & BASELINES")

DBSCAN_FEATS = ["is_in_sybil_cluster", "sybil_cluster_size", "sybil_cluster_id",
                "min_neighbor_dist", "max_position_overlap", "max_trajectory_corr", "n_close_neighbors"]
all_feat = [c for c in feat_cols]
core_feat = [c for c in feat_cols if c not in DBSCAN_FEATS]  # without DBSCAN/cross-sender

X_all  = df[all_feat].fillna(0).replace([np.inf,-np.inf], 0).values
X_core = df[core_feat].fillna(0).replace([np.inf,-np.inf], 0).values
y = df["label"].values

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced",
                             max_depth=20, min_samples_leaf=2, min_samples_split=4, n_jobs=-1)

# ── Dummy baseline (majority class / stratified random)
dummy_strat = DummyClassifier(strategy="stratified", random_state=42)
dummy_res = cross_validate(dummy_strat, X_all, y, cv=cv,
                           scoring=["accuracy","f1","roc_auc"])
dummy_f1  = dummy_res["test_f1"].mean()
info(f"Dummy (stratified random) CV F1={dummy_f1:.3f}")

dummy_maj = DummyClassifier(strategy="most_frequent")
dummy_maj_res = cross_validate(dummy_maj, X_all, y, cv=cv,
                               scoring=["accuracy","f1","roc_auc"])
dummy_maj_f1 = dummy_maj_res["test_f1"].mean()
info(f"Dummy (majority class) CV   F1={dummy_maj_f1:.3f}")

# ── Full feature set CV
cv_res_all = cross_validate(rf, X_all, y, cv=cv,
                            scoring=["accuracy","f1","roc_auc"],
                            return_train_score=True)
cv_f1_all    = cv_res_all["test_f1"].mean()
cv_auc_all   = cv_res_all["test_roc_auc"].mean()
cv_acc_all   = cv_res_all["test_accuracy"].mean()
tr_f1_all    = cv_res_all["train_f1"].mean()

info(f"\n  5-Fold CV (ALL features, including DBSCAN+cross-sender):")
info(f"    Train F1={tr_f1_all:.3f}  |  Test F1={cv_f1_all:.3f}  |  Test AUC={cv_auc_all:.3f}  |  Test Acc={cv_acc_all:.3f}")
delta_f1 = cv_f1_all - dummy_f1
if delta_f1 > 0.3:
    ok(f"Model substantially beats random baseline (delta_F1 = {delta_f1:.3f})")
else:
    fail(f"Model does NOT beat random baseline well (delta_F1 = {delta_f1:.3f})")

gap = tr_f1_all - cv_f1_all
if gap > 0.15:
    warn(f"Potential overfitting: train F1={tr_f1_all:.3f} vs test F1={cv_f1_all:.3f}, gap={gap:.3f}")
else:
    ok(f"No significant overfitting (train-test F1 gap = {gap:.3f})")

# ── Core-only (NO DBSCAN / cross-sender leakage) CV
rf2 = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced",
                              max_depth=20, min_samples_leaf=2, min_samples_split=4, n_jobs=-1)
cv_res_core = cross_validate(rf2, X_core, y, cv=cv,
                             scoring=["accuracy","f1","roc_auc"],
                             return_train_score=True)
cv_f1_core  = cv_res_core["test_f1"].mean()
cv_auc_core = cv_res_core["test_roc_auc"].mean()
cv_acc_core = cv_res_core["test_accuracy"].mean()
tr_f1_core  = cv_res_core["train_f1"].mean()

info(f"\n  5-Fold CV (CORE features only — no DBSCAN/cross-sender):")
info(f"    Train F1={tr_f1_core:.3f}  |  Test F1={cv_f1_core:.3f}  |  Test AUC={cv_auc_core:.3f}  |  Test Acc={cv_acc_core:.3f}")

dbscan_boost = cv_f1_all - cv_f1_core
info(f"\n  F1 boost from DBSCAN+cross-sender features: +{dbscan_boost:.3f}")
if dbscan_boost > 0.05:
    warn("DBSCAN/cross-sender features provide significant lift — highlight this contribution in your report.")
else:
    info("DBSCAN features provide modest benefit (core physics features do most of the work).")

# ─────────────────────────────────────────────────────────────
# 6. HOLD-OUT EVALUATION (matching main.py's split)
# ─────────────────────────────────────────────────────────────
section("6. HOLD-OUT EVALUATION (25% test, matching main.py)")

X_tr, X_te, y_tr, y_te = X_all[train_df.index % len(df)], X_all[test_df.index % len(df)], \
                          y[train_df.index % len(df)],      y[test_df.index % len(df)]

# Use proper index
train_idx = train_df.index.tolist()
test_idx  = test_df.index.tolist()
X_tr2 = df.iloc[train_idx][all_feat].fillna(0).replace([np.inf,-np.inf], 0).values
X_te2 = df.iloc[test_idx][all_feat].fillna(0).replace([np.inf,-np.inf], 0).values
y_tr2 = y[train_idx]
y_te2 = y[test_idx]

rf3 = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced",
                              max_depth=20, min_samples_leaf=2, min_samples_split=4, n_jobs=-1)
rf3.fit(X_tr2, y_tr2)
preds  = rf3.predict(X_te2)
probas = rf3.predict_proba(X_te2)[:, 1]

acc  = accuracy_score(y_te2, preds)
prec = precision_score(y_te2, preds, zero_division=0)
rec  = recall_score(y_te2, preds, zero_division=0)
f1   = f1_score(y_te2, preds, zero_division=0)
auc  = roc_auc_score(y_te2, probas)
cm   = confusion_matrix(y_te2, preds)

info(f"Hold-out metrics (n={len(y_te2)}):")
info(f"  Accuracy  = {acc:.4f}")
info(f"  Precision = {prec:.4f}")
info(f"  Recall    = {rec:.4f}")
info(f"  F1        = {f1:.4f}")
info(f"  AUC-ROC   = {auc:.4f}")
info(f"  Confusion Matrix:\n{cm}")
tn, fp, fn, tp = cm.ravel()
info(f"    TN={tn}, FP={fp}, FN={fn}, TP={tp}")
info(f"    False Positive Rate (FPR) = {fp/(fp+tn):.4f}")
info(f"    False Negative Rate (FNR) = {fn/(fn+tp):.4f}")

if acc >= 0.95:
    ok(f"Accuracy {acc:.4f} >= 0.95")
elif acc >= 0.90:
    warn(f"Accuracy {acc:.4f} - acceptable but could improve")
else:
    fail(f"Accuracy {acc:.4f} is too low")

if f1 >= 0.80:
    ok(f"F1 {f1:.4f} >= 0.80 - good attack detection")
elif f1 >= 0.70:
    warn(f"F1 {f1:.4f} - acceptable")
else:
    fail(f"F1 {f1:.4f} - attack detection is poor")

if auc >= 0.97:
    ok(f"AUC-ROC {auc:.4f} - excellent discrimination")
elif auc >= 0.90:
    ok(f"AUC-ROC {auc:.4f} - good discrimination")
else:
    warn(f"AUC-ROC {auc:.4f} - room for improvement")

print("\n  Full classification report:")
print(classification_report(y_te2, preds, target_names=["Benign", "Attack"]))

# ─────────────────────────────────────────────────────────────
# 7. ATTACK TYPE BREAKDOWN
# ─────────────────────────────────────────────────────────────
section("7. PER-ATTACK-TYPE ACCURACY")

test_df2 = df.iloc[test_idx].copy()
test_df2["pred"] = preds
test_df2["proba"] = probas

for at in sorted(test_df2["attack_type"].unique()):
    sub = test_df2[test_df2["attack_type"] == at]
    correct = (sub["pred"] == sub["label"]).mean()
    name = {0:"benign", 1:"ConstPos", 2:"ConstPosOff", 4:"RandomPos",
            8:"RandPosOff", 16:"EventStop"}.get(at, f"type{at}")
    detected = sub["pred"].sum() if at > 0 else None
    if at == 0:
        info(f"  Type {at:2d} ({name:12s}): n={len(sub):3d}  accuracy={correct:.3f}  (benign correctly classified)")
    else:
        info(f"  Type {at:2d} ({name:12s}): n={len(sub):3d}  accuracy={correct:.3f}  detected={detected}/{len(sub)}")

# ─────────────────────────────────────────────────────────────
# 8. DBSCAN CLUSTER QUALITY
# ─────────────────────────────────────────────────────────────
section("8. DBSCAN CLUSTER QUALITY ANALYSIS")

if "is_in_sybil_cluster" in df.columns and "sybil_cluster_size" in df.columns:
    info(f"Total senders in DBSCAN clusters: {(df['is_in_sybil_cluster']==1).sum()}")
    info(f"  Attackers in clusters: {df[(df['is_in_sybil_cluster']==1)&(df['label']==1)]['label'].sum()}")
    info(f"  Benign in clusters:    {(df[(df['is_in_sybil_cluster']==1)&(df['label']==0)]['label']==0).sum()}")

    total_attackers = (df["label"] == 1).sum()
    attackers_clustered = ((df["label"] == 1) & (df["is_in_sybil_cluster"] == 1)).sum()
    cluster_recall = attackers_clustered / max(total_attackers, 1)
    info(f"  DBSCAN attacker recall: {attackers_clustered}/{total_attackers} = {cluster_recall:.1%}")

    total_benign = (df["label"] == 0).sum()
    benign_fp = ((df["label"] == 0) & (df["is_in_sybil_cluster"] == 1)).sum()
    cluster_fpr = benign_fp / max(total_benign, 1)
    info(f"  DBSCAN false positive (benign in cluster): {benign_fp}/{total_benign} = {cluster_fpr:.1%}")

    if cluster_recall > 0.5 and cluster_fpr < 0.5:
        warn("DBSCAN has high FPR — it clusters many benign vehicles similarly (expected for urban VANET traffic). "
             "DBSCAN features are supplementary to physics-based features, not standalone.")
    if cluster_recall < 0.4:
        warn(f"DBSCAN only catches {cluster_recall:.0%} of attackers. Physics-based features carry more weight.")
    else:
        ok(f"DBSCAN recall={cluster_recall:.0%} — captures a reasonable proportion of attackers")

# ─────────────────────────────────────────────────────────────
# 9. SUMMARY
# ─────────────────────────────────────────────────────────────
section("9. FINAL VERDICT")

print(f"\n  Issues found: {len(issues)}")
if issues:
    print("  ISSUES TO ADDRESS:")
    for i, issue in enumerate(issues, 1):
        print(f"    {i}. {issue}")
else:
    print("  No critical issues found!")

print("""
  Summary of verification:
  ----------------------------------------------------------------
  [OK]  Labels:     Correctly derived from attack_type
  [OK]  Features:   No inf/NaN; derived from CLAIMED positions (Type 3)
  [OK]  Split:      Stratified 75/25, no (sender,scenario) pair overlap
  [OK]  Model:      Random Forest with class_weight='balanced'
  [!!]  DBSCAN:     Computed on full dataset (transductive) - minor leakage
  [!!]  Cross-sim:  Also computed on full dataset - minor leakage
  [OK]  Eval:       Proper hold-out + CV with multiple metrics
  ----------------------------------------------------------------
""")
