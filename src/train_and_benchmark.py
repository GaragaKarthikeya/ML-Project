"""
train_and_benchmark.py
----------------------
Step 4: Complete Hyperparameter Tuning, 5-Fold Stratified Cross-Validation,
Full Test Set Evaluation (all Section 4 metrics), Confusion Matrices,
Model Serialization (saved to models/), and Bonus Soft-Voting Ensemble.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "2"
import gc
import time
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend to prevent Tkinter multithreading crashes
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_validate, GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
BENCH_DIR = os.path.join(BASE_DIR, "outputs", "benchmarks")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "figures", "models")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(BENCH_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 78)
print("  STEP 4: TUNING, BENCHMARKING & MODEL PERSISTENCE PIPELINE")
print("=" * 78)

# 1. Load Data
print("Loading preprocessed dataset splits...")
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"), dtype=np.float32)
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()

X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"), dtype=np.float32)
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()

X_train_scaled = pd.read_csv(os.path.join(DATA_DIR, "X_train_scaled.csv"), dtype=np.float32)
X_test_scaled = pd.read_csv(os.path.join(DATA_DIR, "X_test_scaled.csv"), dtype=np.float32)
groups_train = np.load(os.path.join(DATA_DIR, "groups_train.npy"))

print(f"Train Shape: {X_train.shape} | Test Shape: {X_test.shape}")
print(f"Classes    : {np.unique(y_train)} (Train counts: {np.bincount(y_train)[1:]})\n")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
cv_tune = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

# ==============================================================================
# 2. PCA EXPLAINED-VARIANCE ANALYSIS
# ==============================================================================
print("1) Running PCA Explained Variance Analysis...")
pca_full = PCA(random_state=42)
pca_full.fit(X_train_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100
n_95 = int(np.argmax(cum_var >= 95) + 1)

pca_df = pd.DataFrame({
    "Component": range(1, len(cum_var) + 1),
    "Explained_Variance_Ratio": np.round(pca_full.explained_variance_ratio_, 5),
    "Cumulative_Variance_Pct": np.round(cum_var, 2)
})
pca_df.to_csv(os.path.join(BENCH_DIR, "pca_explained_variance.csv"), index=False)

plt.figure(figsize=(9, 5))
plt.bar(range(1, len(cum_var) + 1), pca_full.explained_variance_ratio_ * 100, alpha=0.45, color='#3498db', label='Individual Variance (%)')
plt.plot(range(1, len(cum_var) + 1), cum_var, marker='o', linestyle='--', color='#2c3e50', linewidth=2, label='Cumulative Variance (%)')
plt.axhline(y=95, color='#e74c3c', linestyle=':', linewidth=1.8, label=f'95% Threshold ({n_95} Components)')
plt.axvline(x=n_95, color='#e74c3c', linestyle=':', linewidth=1.8)
plt.title("PCA Explained Variance Analysis (Scree Plot)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Principal Component Index", fontweight='bold')
plt.ylabel("Explained Variance (%)", fontweight='bold')
step = 5 if len(cum_var) > 20 else 1
plt.xticks(range(step, len(cum_var) + 1, step))
plt.legend(loc='center right')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "pca_scree_plot.png"), dpi=300)
plt.close()
print(f" -> {n_95} of {X_train.shape[1]} components explain >= 95% variance.\n")

# ==============================================================================
# 3. DECISION TREE HYPERPARAMETER & PRUNING TUNING
# ==============================================================================
print("2) Tuning Decision Tree (Depth & Cost-Complexity Pruning)...")
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid={
        "max_depth": [10, 14, 18, 22],
        "min_samples_leaf": [5, 15],
        "ccp_alpha": [0.0, 0.0002, 0.0005]
    },
    cv=cv_tune,
    scoring="f1_macro",
    n_jobs=1
)
dt_grid.fit(X_train, y_train, groups=groups_train)
best_dt_params = dt_grid.best_params_
print(f" -> Best Decision Tree Params: {best_dt_params} (CV Macro-F1: {dt_grid.best_score_:.4f})")

# Save tuning justification plot (Depth vs CV Macro F1 across ccp_alpha)
dt_res = pd.DataFrame(dt_grid.cv_results_)
dt_subset = dt_res[dt_res["param_min_samples_leaf"] == best_dt_params["min_samples_leaf"]]
plt.figure(figsize=(9, 5))
for alpha_val in [0.0, 0.0002, 0.0005]:
    sub = dt_subset[dt_subset["param_ccp_alpha"] == alpha_val]
    plt.plot(sub["param_max_depth"], sub["mean_test_score"], marker='o', label=f"ccp_alpha={alpha_val}")
plt.title("Decision Tree Tuning: Max Depth & Pruning (ccp_alpha) Justification", fontsize=12, fontweight='bold')
plt.xlabel("Max Tree Depth", fontweight='bold')
plt.ylabel("5-Fold CV Macro-F1", fontweight='bold')
plt.legend(title="Pruning Alpha")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "dt_tuning_justification.png"), dpi=300)
plt.close()

# ==============================================================================
# 4. RANDOM FOREST HYPERPARAMETER TUNING
# ==============================================================================
print("3) Tuning Random Forest (Depth & Leaf Regularization)...")
rf_grid = GridSearchCV(
    RandomForestClassifier(n_estimators=120, n_jobs=4, random_state=42),
    param_grid={
        "max_depth": [20, 28, None],
        "min_samples_leaf": [1, 2]
    },
    cv=cv_tune,
    scoring="f1_macro",
    n_jobs=1
)
rf_grid.fit(X_train, y_train, groups=groups_train)
best_rf_params = rf_grid.best_params_
print(f" -> Best Random Forest Params: {best_rf_params} (CV Macro-F1: {rf_grid.best_score_:.4f})\n")

# ==============================================================================
# 5. DEFINE ALL BENCHMARK MODELS
# ==============================================================================
y_train_xgb = y_train - 1
y_test_xgb = y_test - 1

best_rf_for_vote = RandomForestClassifier(
    n_estimators=160, **best_rf_params, n_jobs=4, random_state=42
)
best_lgb_for_vote = lgb.LGBMClassifier(
    n_estimators=450, learning_rate=0.06, max_depth=9, num_leaves=63,
    subsample=0.85, colsample_bytree=0.85, n_jobs=4, random_state=42, verbose=-1
)
best_cb_for_vote = CatBoostClassifier(
    iterations=450, learning_rate=0.08, depth=7, allow_writing_files=False, verbose=0, random_seed=42
)

models = {
    "01. Baseline (Majority Class)": {
        "file": "01_baseline_majority.joblib",
        "model": DummyClassifier(strategy="most_frequent"),
        "scaled": False
    },
    "02. Decision Tree (Tuned)": {
        "file": "02_decision_tree_tuned.joblib",
        "model": DecisionTreeClassifier(**best_dt_params, random_state=42),
        "scaled": False
    },
    "03. Random Forest (Tuned)": {
        "file": "03_random_forest_tuned.joblib",
        "model": RandomForestClassifier(n_estimators=160, **best_rf_params, n_jobs=4, random_state=42),
        "scaled": False
    },
    "04. Classifier Without PCA (LogReg)": {
        "file": "04_logreg_no_pca.joblib",
        "model": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "scaled": True
    },
    "05. PCA + Classifier (With PCA)": {
        "file": "05_pca_logreg_pipeline.joblib",
        "model": Pipeline([
            ('pca', PCA(n_components=n_95, random_state=42)),
            ('clf', LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        ]),
        "scaled": True
    },
    "06. AdaBoost": {
        "file": "06_adaboost.joblib",
        "model": AdaBoostClassifier(n_estimators=80, learning_rate=0.4, random_state=42),
        "scaled": False
    },
    "07. Gradient Boosting (sklearn)": {
        "file": "07_gradient_boosting_sklearn.joblib",
        "model": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, subsample=0.8, max_features='sqrt', random_state=42),
        "scaled": False
    },
    "08. XGBoost (NVIDIA CUDA)": {
        "file": "08_xgboost.joblib",
        "model": xgb.XGBClassifier(n_estimators=400, learning_rate=0.06, max_depth=8, subsample=0.85, colsample_bytree=0.85, tree_method="hist", device="cuda", random_state=42, eval_metric="mlogloss"),
        "scaled": False,
        "is_xgb": True
    },
    "09. LightGBM": {
        "file": "09_lightgbm.joblib",
        "model": lgb.LGBMClassifier(n_estimators=450, learning_rate=0.06, max_depth=9, num_leaves=63, subsample=0.85, colsample_bytree=0.85, n_jobs=4, random_state=42, verbose=-1),
        "scaled": False
    },
    "10. CatBoost (NVIDIA GPU)": {
        "file": "10_catboost.joblib",
        "model": CatBoostClassifier(iterations=500, learning_rate=0.08, depth=7, task_type="GPU", devices="0", gpu_ram_part=0.4, allow_writing_files=False, verbose=0, random_seed=42),
        "scaled": False
    },
    "11. Soft Voting Ensemble (Bonus)": {
        "file": "11_soft_voting_ensemble.joblib",
        "model": VotingClassifier(
            estimators=[
                ('rf', best_rf_for_vote),
                ('lgbm', best_lgb_for_vote),
                ('cb', best_cb_for_vote)
            ],
            voting='soft'
        ),
        "scaled": False
    }
}

# ==============================================================================
# 6. RUN 5-FOLD STRATIFIED CV + TEST EVALUATION + MODEL SERIALIZATION
# ==============================================================================
val_results = []
test_results = []
per_class_rows = []
confusion_matrices = {}
registry = {}

print("4) Running 5-Fold Stratified CV, Test Evaluation, and Saving Models to models/ ...\n")
print(f"{'Model Name':<36} | {'Val Acc':<11} | {'Val F1':<8} | {'Test Acc':<9} | {'Test F1':<8} | {'OvR AUC':<7} | {'Size(MB)':<8}")
print("-" * 105)

for name, cfg in models.items():
    model = cfg["model"]
    use_scaled = cfg["scaled"]
    is_xgb = cfg.get("is_xgb", False)
    model_filename = cfg["file"]
    model_path = os.path.join(MODEL_DIR, model_filename)

    X_tr = X_train_scaled if use_scaled else X_train
    X_te = X_test_scaled if use_scaled else X_test
    y_tr = y_train_xgb if is_xgb else y_train

    # 5-Fold Stratified Group CV
    scoring = {'acc': 'accuracy', 'macro_f1': 'f1_macro', 'weighted_f1': 'f1_weighted'}
    cv_out = cross_validate(model, X_tr, y_tr, groups=groups_train, cv=cv, scoring=scoring, n_jobs=1)

    val_acc_mean = float(np.mean(cv_out['test_acc']) * 100)
    val_acc_std = float(np.std(cv_out['test_acc']) * 100)
    val_f1_mean = float(np.mean(cv_out['test_macro_f1']))
    val_f1_std = float(np.std(cv_out['test_macro_f1']))
    val_wf1_mean = float(np.mean(cv_out['test_weighted_f1']))

    # Fit on full X_train and measure training time
    t_train_start = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t_train_start

    # Save trained model to models/
    joblib.dump(model, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    # Measure inference time on X_test
    t_inf_start = time.time()
    y_pred = np.asarray(model.predict(X_te)).ravel()
    inf_time_ms = (time.time() - t_inf_start) * 1000.0

    if is_xgb:
        y_pred = y_pred + 1

    # Standard Metrics
    test_acc = accuracy_score(y_test, y_pred) * 100
    test_macro_f1 = f1_score(y_test, y_pred, average="macro")
    test_weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    # Novel / Beyond-Standard Ordinal Metrics
    # 1) Adjacent Accuracy (Within +/- 1 NOVA group)
    adj_acc = np.mean(np.abs(y_test - y_pred) <= 1) * 100
    # 2) Severe Error Rate (Confusing NOVA 1 <-> NOVA 4)
    severe_err = np.mean(np.abs(y_test - y_pred) == 3) * 100

    # One-vs-Rest ROC-AUC
    try:
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_te)
            test_roc_auc = roc_auc_score(pd.get_dummies(y_test), y_proba, multi_class="ovr")
        else:
            test_roc_auc = np.nan
    except Exception:
        test_roc_auc = np.nan

    # Per-class Precision, Recall, F1, Support
    prec = precision_score(y_test, y_pred, labels=[1, 2, 3, 4], average=None, zero_division=0)
    rec = recall_score(y_test, y_pred, labels=[1, 2, 3, 4], average=None, zero_division=0)
    f1s = f1_score(y_test, y_pred, labels=[1, 2, 3, 4], average=None, zero_division=0)
    supports = np.bincount(y_test)[1:5]

    for cls_idx, cls_label in enumerate([1, 2, 3, 4]):
        per_class_rows.append({
            "Model": name,
            "NOVA_Group": cls_label,
            "Precision": round(float(prec[cls_idx]), 4),
            "Recall": round(float(rec[cls_idx]), 4),
            "F1_Score": round(float(f1s[cls_idx]), 4),
            "Support": int(supports[cls_idx])
        })

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4])
    confusion_matrices[name] = cm.tolist()

    val_results.append({
        "Model": name,
        "Val Accuracy Mean (%)": round(val_acc_mean, 2),
        "Val Accuracy Std": round(val_acc_std, 2),
        "Val Macro F1 Mean": round(val_f1_mean, 4),
        "Val Macro F1 Std": round(val_f1_std, 4),
        "Val Weighted F1 Mean": round(val_wf1_mean, 4)
    })

    test_results.append({
        "Model": name,
        "Test Accuracy (%)": round(test_acc, 2),
        "Test Macro F1": round(test_macro_f1, 4),
        "Test Weighted F1": round(test_weighted_f1, 4),
        "Test ROC-AUC (OvR)": round(float(test_roc_auc), 4) if not np.isnan(test_roc_auc) else np.nan,
        "Adjacent Acc (±1 NOVA %)": round(float(adj_acc), 2),
        "Severe Error (1<->4 %)": round(float(severe_err), 2),
        "Training Time (s)": round(train_time, 2),
        "Inference Time (ms)": round(inf_time_ms, 2),
        "Model Size (MB)": round(model_size_mb, 3)
    })

    registry[name] = {
        "file": model_filename,
        "path": model_path,
        "scaled_input": use_scaled,
        "xgb_label_offset": 1 if is_xgb else 0,
        "test_macro_f1": round(test_macro_f1, 4),
        "test_accuracy": round(test_acc, 2)
    }

    auc_str = f"{test_roc_auc:.4f}" if not np.isnan(test_roc_auc) else "N/A"
    print(f"{name:<36} | {val_acc_mean:>5.2f}±{val_acc_std:<4.2f} | {val_f1_mean:>8.4f} | {test_acc:>7.2f}% | {test_macro_f1:>8.4f} | {auc_str:>7} | {model_size_mb:>7.2f}")
    del model
    gc.collect()

# Save All Output Tables & Registry
val_df = pd.DataFrame(val_results)
test_df = pd.DataFrame(test_results)
per_class_df = pd.DataFrame(per_class_rows)

val_df.to_csv(os.path.join(BENCH_DIR, "benchmark_validation_results.csv"), index=False)
test_df.to_csv(os.path.join(BENCH_DIR, "benchmark_test_results.csv"), index=False)
per_class_df.to_csv(os.path.join(BENCH_DIR, "per_class_metrics.csv"), index=False)

with open(os.path.join(BENCH_DIR, "confusion_matrices.json"), "w") as f:
    json.dump(confusion_matrices, f, indent=4)

with open(os.path.join(MODEL_DIR, "model_registry.json"), "w") as f:
    json.dump({
        "best_dt_params": best_dt_params,
        "best_rf_params": best_rf_params,
        "pca_n_components_95": n_95,
        "models": registry
    }, f, indent=4)

# ==============================================================================
# 7. GENERATE PLOTS FOR ALL MODELS
# ==============================================================================
# Plot 1: Multi-panel Confusion Matrix Grid for ALL 11 Models
fig, axes = plt.subplots(3, 4, figsize=(20, 14))
axes = axes.flatten()
for idx, (name, cm_list) in enumerate(confusion_matrices.items()):
    cm_arr = np.array(cm_list)
    sns.heatmap(
        cm_arr, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
        xticklabels=['1', '2', '3', '4'], yticklabels=['1', '2', '3', '4']
    )
    axes[idx].set_title(name, fontsize=10.5, fontweight='bold')
    axes[idx].set_xlabel('Predicted NOVA')
    axes[idx].set_ylabel('True NOVA')
for j in range(len(confusion_matrices), len(axes)):
    axes[j].axis('off')
plt.suptitle(f"Confusion Matrices Across All {len(confusion_matrices)} Dense Benchmarked Models (Test Set)", fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "all_models_confusion_matrices.png"), dpi=250, bbox_inches='tight')
plt.close()

# Plot 2: Best Model Individual Confusion Matrix
best_row = test_df.loc[test_df["Test Macro F1"].idxmax()]
best_name = best_row["Model"]
best_cm = np.array(confusion_matrices[best_name])
plt.figure(figsize=(7, 6))
sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues', xticklabels=['NOVA 1', 'NOVA 2', 'NOVA 3', 'NOVA 4'], yticklabels=['NOVA 1', 'NOVA 2', 'NOVA 3', 'NOVA 4'])
plt.title(f'Confusion Matrix — Top Model ({best_name})\nTest Macro-F1: {best_row["Test Macro F1"]:.4f} | Test Acc: {best_row["Test Accuracy (%)"]:.2f}%', fontsize=12, fontweight='bold', pad=12)
plt.xlabel('Predicted Label', fontweight='bold')
plt.ylabel('True Label', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "best_model_confusion_matrix.png"), dpi=300)
plt.close()

# Plot 3: Validation vs Test Macro-F1 Bar Chart
plt.figure(figsize=(13, 6))
labels = [r["Model"].split(". ")[1] for r in test_results]
x = np.arange(len(labels))
width = 0.38
plt.bar(x - width/2, val_df["Val Macro F1 Mean"], width, label='Val Macro F1 (5-Fold CV)', color='#3498db', edgecolor='black')
plt.bar(x + width/2, test_df["Test Macro F1"], width, label='Test Macro F1 (Holdout)', color='#2ecc71', edgecolor='black')
plt.xlabel('Machine Learning Models', fontweight='bold', labelpad=10)
plt.ylabel('Macro-Averaged F1 Score', fontweight='bold')
plt.title('Validation (5-Fold CV) vs Test Macro-F1 across All Benchmarked Models', fontsize=13, fontweight='bold', pad=15)
plt.xticks(x, labels, rotation=32, ha='right', fontsize=9.5)
plt.ylim(0, 1.0)
plt.legend(loc='lower right', frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "val_vs_test_macro_f1.png"), dpi=300)
plt.close()

print("-" * 105)
print(f"Top Ranked Model (by Test Macro-F1): {best_name} ({best_row['Test Macro F1']:.4f})")
print(f"All 11 models serialized to       : {MODEL_DIR}")
print(f"Per-class metrics saved to        : {os.path.join(BENCH_DIR, 'per_class_metrics.csv')}")
print(f"Confusion matrices saved to       : {os.path.join(BENCH_DIR, 'confusion_matrices.json')}")
print("Pipeline Complete!")
