"""
extra_analysis.py
-----------------
Step 5: Systematic Extra Analysis & Visualization (6 Marks Total — 3 Selected Activities)
Activities Implemented Across Models:
  A. Feature Analysis & Ablation Studies (2 Marks)
  E. Error Analysis (2 Marks)
  F. Model Interpretability & Explainability + 2D Class Separation (2 Marks)

Outputs all CSV tables, JSON summaries, and high-res PNG visualizations into:
  E:/ML/Project/dataset/extra_analysis/
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "2"
import json
import time
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", font="sans-serif")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "extra_analysis")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures", "extra_analysis")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 78)
print("  STEP 5: EXTRA ANALYSIS & VISUALIZATION (ACTIVITIES A, E, F)")
print("=" * 78)

# 1. Load Data, Metadata & Saved Models
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"), dtype=np.float32)
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"), dtype=np.float32)
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()
X_test_scaled = pd.read_csv(os.path.join(DATA_DIR, "X_test_scaled.csv"), dtype=np.float32)
test_meta = pd.read_csv(os.path.join(DATA_DIR, "test_metadata.csv"), dtype={"code": str})

with open(os.path.join(DATA_DIR, "preprocessing_metadata.json"), "r") as f:
    meta = json.load(f)

groups = meta["feature_groups"]
nut_cols = groups["nutrition"]
add_cols = groups["additives"]
ing_cols = groups["ingredients"]
cat_cols = groups["categories_and_meta"]

# Load pre-trained models from models/
dt_model = joblib.load(os.path.join(MODEL_DIR, "02_decision_tree_tuned.joblib"))
rf_model = joblib.load(os.path.join(MODEL_DIR, "03_random_forest_tuned.joblib"))
xgb_model = joblib.load(os.path.join(MODEL_DIR, "08_xgboost.joblib"))
lgb_model = joblib.load(os.path.join(MODEL_DIR, "09_lightgbm.joblib"))
cb_model = joblib.load(os.path.join(MODEL_DIR, "10_catboost.joblib"))

# ==============================================================================
# ACTIVITY A: FEATURE ANALYSIS & ABLATION STUDIES (2 MARKS)
# ==============================================================================
print("\n[Activity A] Running Systematic Feature Ablation Across 4 Model Families...")

ablation_configs = {
    "1. Nutrition Only": nut_cols,
    "2. Additives Only": add_cols,
    "3. Ingredients Only": ing_cols,
    "4. Categories & Meta Only": cat_cols,
    "5. Nutrition + Additives": nut_cols + add_cols,
    "6. Nutrition + Additives + Ingredients": nut_cols + add_cols + ing_cols,
    "7. Full Package (All 4 Groups)": list(X_train.columns),
}

ablation_rows = []
y_train_xgb = y_train - 1

for cfg_name, cols in ablation_configs.items():
    X_tr_sub = X_train[cols]
    X_te_sub = X_test[cols]

    # Evaluate across 4 distinct model architectures
    sub_models = {
        "Decision Tree": (DecisionTreeClassifier(max_depth=18, min_samples_leaf=5, ccp_alpha=0.0002, random_state=42), False),
        "Random Forest": (RandomForestClassifier(n_estimators=120, max_depth=28, min_samples_leaf=1, n_jobs=4, random_state=42), False),
        "XGBoost (CUDA)": (xgb.XGBClassifier(n_estimators=300, learning_rate=0.07, max_depth=8, subsample=0.85, colsample_bytree=0.85, tree_method="hist", device="cuda", random_state=42, eval_metric="mlogloss"), True),
        "LightGBM": (lgb.LGBMClassifier(n_estimators=350, learning_rate=0.07, max_depth=9, num_leaves=63, subsample=0.85, colsample_bytree=0.85, n_jobs=4, random_state=42, verbose=-1), False),
    }

    for m_name, (m_obj, is_xgb) in sub_models.items():
        t0 = time.time()
        if cfg_name.startswith("7."):
            # Reuse frozen full-package models for exact consistency
            m_obj = {"Decision Tree": dt_model, "Random Forest": rf_model, "XGBoost (CUDA)": xgb_model, "LightGBM": lgb_model}[m_name]
            fit_sec = 0.0
        else:
            m_obj.fit(X_tr_sub, y_train_xgb if is_xgb else y_train)
            fit_sec = time.time() - t0

        y_pred = np.asarray(m_obj.predict(X_te_sub)).ravel()
        if is_xgb:
            y_pred = y_pred + 1

        acc = accuracy_score(y_test, y_pred) * 100
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        per_f1 = f1_score(y_test, y_pred, labels=[1, 2, 3, 4], average=None)

        ablation_rows.append({
            "Feature_Set": cfg_name,
            "Num_Features": len(cols),
            "Model": m_name,
            "Test_Accuracy_Pct": round(acc, 2),
            "Test_Macro_F1": round(macro_f1, 4),
            "NOVA1_F1": round(float(per_f1[0]), 4),
            "NOVA2_F1": round(float(per_f1[1]), 4),
            "NOVA3_F1": round(float(per_f1[2]), 4),
            "NOVA4_F1": round(float(per_f1[3]), 4),
            "Train_Sec": round(fit_sec, 2)
        })
    print(f" -> Finished ablation subset: {cfg_name} ({len(cols)} features)")

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(os.path.join(OUT_DIR, "ablation_study_results.csv"), index=False)

# Plot A1: Grouped Bar Chart — Macro-F1 by Feature Subset across Models
plt.figure(figsize=(13, 6))
sns.barplot(data=ablation_df, x="Feature_Set", y="Test_Macro_F1", hue="Model", palette="viridis", edgecolor="black")
plt.title("Activity A: Feature Ablation Study — How Much NOVA Signal Each Information Type Recovers", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Input Feature Configuration", fontweight="bold")
plt.ylabel("Test Macro-F1 Score", fontweight="bold")
plt.xticks(rotation=22, ha="right")
plt.ylim(0.50, 1.01)
plt.legend(title="Model Architecture", loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "1_ablation_macro_f1.png"), dpi=300)
plt.close()

# Plot A2: Per-Class F1 Heatmap for Champion LightGBM across Ablation Subsets
lgb_ab = ablation_df[ablation_df["Model"] == "LightGBM"].set_index("Feature_Set")[["NOVA1_F1", "NOVA2_F1", "NOVA3_F1", "NOVA4_F1"]]
lgb_ab.columns = ["NOVA 1 (Fresh)", "NOVA 2 (Culinary)", "NOVA 3 (Processed)", "NOVA 4 (Ultra)"]
plt.figure(figsize=(9, 5.5))
sns.heatmap(lgb_ab, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0.60, vmax=1.0, linewidths=0.5)
plt.title("LightGBM Per-Class F1 Across Feature Subsets (Ablation Heatmap)", fontsize=12, fontweight="bold", pad=12)
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "2_ablation_per_class_f1.png"), dpi=300)
plt.close()

# ==============================================================================
# ACTIVITY E: SYSTEMATIC ERROR ANALYSIS (2 MARKS)
# ==============================================================================
print(f"\n[Activity E] Performing Cross-Model Error Analysis on Test Set ({len(X_test):,} Products)...")

preds = {
    "LightGBM": np.asarray(lgb_model.predict(X_test)).ravel(),
    "XGBoost": np.asarray(xgb_model.predict(X_test)).ravel() + 1,
    "Random Forest": np.asarray(rf_model.predict(X_test)).ravel(),
    "Decision Tree": np.asarray(dt_model.predict(X_test)).ravel(),
    "CatBoost": np.asarray(cb_model.predict(X_test)).ravel(),
}
proba_lgb = lgb_model.predict_proba(X_test)
conf_lgb = np.max(proba_lgb, axis=1)

err_df = test_meta.copy()
err_df["true_nova"] = y_test
for m_name, p_arr in preds.items():
    err_df[f"pred_{m_name}"] = p_arr
    err_df[f"err_{m_name}"] = (p_arr != y_test).astype(int)

err_df["lgbm_confidence"] = np.round(conf_lgb, 4)
err_df["num_models_wrong"] = err_df[[f"err_{m}" for m in preds]].sum(axis=1)
err_df["additives_n"] = X_test["additives_n"].values
err_df["ingredients_n"] = X_test["ingredients_n"].values
err_df["ing_char_len"] = X_test["ing_char_len"].values
err_df["missing_nutrients_count"] = X_test[[c for c in nut_cols if c.startswith("miss_")]].sum(axis=1).values

# 1) Confusion Pair Analysis for LightGBM vs XGBoost vs Random Forest
lgb_wrong = err_df[err_df["err_LightGBM"] == 1].copy()
lgb_wrong["pair"] = "NOVA " + lgb_wrong["true_nova"].astype(str) + " -> Pred " + lgb_wrong["pred_LightGBM"].astype(str)
pair_counts = lgb_wrong["pair"].value_counts().reset_index()
pair_counts.columns = ["Error_Transition", "LightGBM_Count"]

xgb_wrong = err_df[err_df["err_XGBoost"] == 1].copy()
xgb_wrong["pair"] = "NOVA " + xgb_wrong["true_nova"].astype(str) + " -> Pred " + xgb_wrong["pred_XGBoost"].astype(str)
rf_wrong = err_df[err_df["err_Random Forest"] == 1].copy()
rf_wrong["pair"] = "NOVA " + rf_wrong["true_nova"].astype(str) + " -> Pred " + rf_wrong["pred_Random Forest"].astype(str)

pair_summary = pair_counts.merge(
    xgb_wrong["pair"].value_counts().rename("XGBoost_Count"), left_on="Error_Transition", right_index=True, how="left"
).merge(
    rf_wrong["pair"].value_counts().rename("RandomForest_Count"), left_on="Error_Transition", right_index=True, how="left"
).fillna(0)
for col in ["XGBoost_Count", "RandomForest_Count"]:
    pair_summary[col] = pair_summary[col].astype(int)
pair_summary.to_csv(os.path.join(OUT_DIR, "error_pair_summary.csv"), index=False)

# 2) Error Rate by Product Characteristics
err_df["Zero_Additives"] = np.where(err_df["additives_n"] == 0, "additives_n == 0", "additives_n > 0")
err_df["Missing_Nutrients"] = np.where(err_df["missing_nutrients_count"] >= 2, "2+ Missing Nutrients", "Complete/1 Missing")
err_df["Ingredient_Length"] = np.where(err_df["ing_char_len"] < 40, "Short Text (<40 chars)", "Normal/Long (>=40 chars)")

char_stats = []
for grp_col in ["Zero_Additives", "Missing_Nutrients", "Ingredient_Length"]:
    for val, sub in err_df.groupby(grp_col):
        char_stats.append({
            "Characteristic": grp_col,
            "Segment": val,
            "Count": len(sub),
            "LightGBM_Error_Pct": round(sub["err_LightGBM"].mean() * 100, 2),
            "XGBoost_Error_Pct": round(sub["err_XGBoost"].mean() * 100, 2),
            "RandomForest_Error_Pct": round(sub["err_Random Forest"].mean() * 100, 2)
        })
char_df = pd.DataFrame(char_stats)
char_df.to_csv(os.path.join(OUT_DIR, "error_rates_by_characteristics.csv"), index=False)

# Save concrete misclassified examples (prioritizing high-confidence consensus errors — likely noisy ground-truth!)
hard_examples = lgb_wrong.sort_values(by=["num_models_wrong", "lgbm_confidence"], ascending=[False, False]).head(100)
hard_examples[[
    "code", "product_name", "true_nova", "pred_LightGBM", "pred_XGBoost",
    "pred_Random Forest", "lgbm_confidence", "num_models_wrong",
    "additives_n", "ingredients_text", "categories_tags"
]].to_csv(os.path.join(OUT_DIR, "error_examples_detailed.csv"), index=False)

all_5_wrong = int((err_df["num_models_wrong"] == 5).sum())
top3_wrong = int(((err_df["err_LightGBM"] == 1) & (err_df["err_XGBoost"] == 1) & (err_df["err_Random Forest"] == 1)).sum())
print(f" -> LightGBM total test errors: {len(lgb_wrong)} / {len(err_df)} ({len(lgb_wrong)/len(err_df)*100:.2f}%)")
print(f" -> Consensus errors (ALL top 3 models wrong): {top3_wrong} products | ALL 5 models wrong: {all_5_wrong}")

# Plot E1: Error Patterns (Top Confusion Transitions + Error Rate by Characteristic)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
top_pairs = pair_summary.head(8).melt(id_vars="Error_Transition", var_name="Model", value_name="Count")
top_pairs["Model"] = top_pairs["Model"].str.replace("_Count", "")
sns.barplot(data=top_pairs, y="Error_Transition", x="Count", hue="Model", ax=axes[0], palette="Set2", edgecolor="black")
axes[0].set_title("Top Misclassification Pairs Across Top 3 Models", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Misclassified Test Products", fontweight="bold")
axes[0].set_ylabel("True -> Predicted Transition", fontweight="bold")

char_melt = char_df.melt(id_vars=["Characteristic", "Segment", "Count"], value_vars=["LightGBM_Error_Pct", "XGBoost_Error_Pct", "RandomForest_Error_Pct"], var_name="Model", value_name="Error_Pct")
char_melt["Model"] = char_melt["Model"].str.replace("_Error_Pct", "")
sns.barplot(data=char_melt, y="Segment", x="Error_Pct", hue="Model", ax=axes[1], palette="Set1", edgecolor="black")
axes[1].set_title("Error Rate (%) by Product Data Characteristics", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Misclassification Rate (%)", fontweight="bold")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "3_error_analysis_patterns.png"), dpi=300)
plt.close()

# ==============================================================================
# ACTIVITY F: MODEL INTERPRETABILITY, EXPLAINABILITY & 2D SEPARATION (2 MARKS)
# ==============================================================================
print("\n[Activity F] Computing Cross-Model Feature Importance, Permutation Importance & 2D Separation...")

feat_names = list(X_train.columns)
def get_group(col):
    if col in nut_cols: return "Nutrition & Ratios"
    if col in add_cols: return "Additives & E-Nums"
    if col in ing_cols: return "Ingredients Text"
    return "Categories & Market"

imp_df = pd.DataFrame({
    "Feature": feat_names,
    "Group": [get_group(c) for c in feat_names],
    "DecisionTree_Imp": dt_model.feature_importances_ / (dt_model.feature_importances_.sum() + 1e-12),
    "RandomForest_Imp": rf_model.feature_importances_ / (rf_model.feature_importances_.sum() + 1e-12),
    "XGBoost_Imp": xgb_model.feature_importances_ / (xgb_model.feature_importances_.sum() + 1e-12),
    "LightGBM_Imp": lgb_model.feature_importances_ / (lgb_model.feature_importances_.sum() + 1e-12),
})
imp_df["Mean_Normalized_Imp"] = imp_df[["DecisionTree_Imp", "RandomForest_Imp", "XGBoost_Imp", "LightGBM_Imp"]].mean(axis=1)
imp_df = imp_df.sort_values("LightGBM_Imp", ascending=False)
imp_df.to_csv(os.path.join(OUT_DIR, "feature_importance_summary.csv"), index=False)

# Group-level normalized importance across all 4 models
grp_imp = imp_df.groupby("Group")[["DecisionTree_Imp", "RandomForest_Imp", "XGBoost_Imp", "LightGBM_Imp"]].sum() * 100
grp_imp.to_csv(os.path.join(OUT_DIR, "group_importance_share.csv"))

# Plot F1: Group Importance Share Across 4 Models
plt.figure(figsize=(10, 5.5))
grp_melt = grp_imp.reset_index().melt(id_vars="Group", var_name="Model", value_name="Share_Pct")
grp_melt["Model"] = grp_melt["Model"].str.replace("_Imp", "")
sns.barplot(data=grp_melt, x="Group", y="Share_Pct", hue="Model", palette="coolwarm", edgecolor="black")
plt.title("Activity F: Feature Group Contribution Share (%) Across Tree Models", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Package Information Group", fontweight="bold")
plt.ylabel("Total Feature Importance Share (%)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "4_feature_group_importance.png"), dpi=300)
plt.close()

# Plot F2: Top 20 Features in Champion LightGBM + Comparison with RF & XGBoost
top20 = imp_df.head(20)
plt.figure(figsize=(11, 7.5))
sns.barplot(data=top20, y="Feature", x="LightGBM_Imp", color="#2980b9", edgecolor="black", label="LightGBM (Normalized Split Share)")
plt.title("Top 20 Most Influential Features Driving Champion LightGBM Predictions", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Normalized Feature Importance", fontweight="bold")
plt.ylabel("Feature Name", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "5_top_20_features_lightgbm.png"), dpi=300)
plt.close()

# Permutation Importance on X_test for Champion LightGBM (Measures true test Macro-F1 drop!)
print(" -> Running Permutation Importance on Holdout Test Set (LightGBM, n_repeats=3)...")
perm = permutation_importance(lgb_model, X_test, y_test, scoring="f1_macro", n_repeats=3, random_state=42, n_jobs=2)
perm_df = pd.DataFrame({
    "Feature": feat_names,
    "Group": [get_group(c) for c in feat_names],
    "MacroF1_Drop_Mean": np.round(perm.importances_mean, 5),
    "MacroF1_Drop_Std": np.round(perm.importances_std, 5)
}).sort_values("MacroF1_Drop_Mean", ascending=False)
perm_df.to_csv(os.path.join(OUT_DIR, "permutation_importance.csv"), index=False)

# Plot F3: 2D Class Separation Visualization (PCA + t-SNE on 3,000 stratified test products)
print(" -> Generating 2D Class Separation Visualization (PCA + t-SNE on 3,000 test products)...")
rng = np.random.RandomState(42)
sample_idx = []
for cls in [1, 2, 3, 4]:
    cls_indices = np.where(y_test == cls)[0]
    n_take = min(750, len(cls_indices))
    sample_idx.extend(rng.choice(cls_indices, size=n_take, replace=False))
sample_idx = np.array(sample_idx)

X_vis = X_test_scaled.iloc[sample_idx].values
y_vis = y_test[sample_idx]

pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_vis)
tsne_2d = TSNE(n_components=2, perplexity=35, max_iter=600, random_state=42, init="pca", learning_rate="auto").fit_transform(X_vis)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
palette = {1: "#2ecc71", 2: "#3498db", 3: "#f39c12", 4: "#e74c3c"}
labels_map = {1: "NOVA 1 (Fresh)", 2: "NOVA 2 (Culinary)", 3: "NOVA 3 (Processed)", 4: "NOVA 4 (Ultra-Processed)"}

for cls in [1, 2, 3, 4]:
    mask = (y_vis == cls)
    axes[0].scatter(pca_2d[mask, 0], pca_2d[mask, 1], c=palette[cls], label=labels_map[cls], alpha=0.55, s=16, edgecolors="none")
    axes[1].scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], c=palette[cls], label=labels_map[cls], alpha=0.55, s=16, edgecolors="none")

axes[0].set_title("2D Linear PCA Projection (First 2 Components)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Principal Component 1", fontweight="bold")
axes[0].set_ylabel("Principal Component 2", fontweight="bold")
axes[0].legend(loc="best", markerscale=1.6)

axes[1].set_title("2D Non-Linear t-SNE Projection (Class Clusters & Overlap)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("t-SNE Dimension 1", fontweight="bold")
axes[1].set_ylabel("t-SNE Dimension 2", fontweight="bold")
axes[1].legend(loc="best", markerscale=1.6)

plt.suptitle("2D Visualization of Food Products by NOVA Processing Group (Test Sample, N=3,000)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "6_2d_class_separation_pca_tsne.png"), dpi=300, bbox_inches="tight")
plt.close()

# Plot F4: Prediction Confidence Distribution (Correct vs Misclassified)
plt.figure(figsize=(9, 5))
correct_conf = err_df[err_df["err_LightGBM"] == 0]["lgbm_confidence"]
wrong_conf = err_df[err_df["err_LightGBM"] == 1]["lgbm_confidence"]
sns.kdeplot(correct_conf, label=f"Correct Predictions (n={len(correct_conf):,})", fill=True, color="#2ecc71", alpha=0.4)
sns.kdeplot(wrong_conf, label=f"Misclassified Products (n={len(wrong_conf):,})", fill=True, color="#e74c3c", alpha=0.4)
plt.title("LightGBM Prediction Confidence: Correct vs. Misclassified Test Products", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Maximum Predicted Class Probability (Confidence)", fontweight="bold")
plt.ylabel("Density", fontweight="bold")
plt.xlim(0.25, 1.02)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "7_prediction_confidence_calibration.png"), dpi=300)
plt.close()

# Save comprehensive JSON summary for Step 5
summary = {
    "activities_completed": ["A: Feature Analysis & Ablation Studies", "E: Error Analysis", "F: Model Interpretability, Explainability & 2D Visualization"],
    "lightgbm_test_errors": int(len(lgb_wrong)),
    "lightgbm_test_total": int(len(err_df)),
    "consensus_errors_top3_models": top3_wrong,
    "consensus_errors_all5_models": all_5_wrong,
    "mean_confidence_correct": round(float(correct_conf.mean()), 4),
    "mean_confidence_wrong": round(float(wrong_conf.mean()), 4),
    "top_10_permutation_features": perm_df.head(10).to_dict(orient="records"),
    "top_5_error_pairs": pair_summary.head(5).to_dict(orient="records")
}
with open(os.path.join(OUT_DIR, "extra_analysis_summary.json"), "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 78)
print("  STEP 5 COMPLETE! ALL ANALYSES SAVED TO outputs/extra_analysis/ & outputs/figures/extra_analysis/")
print("=" * 78)
