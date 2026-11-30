"""
train_sparse_models.py
----------------------
Trains, cross-validates (5-fold StratifiedGroupKFold on train), evaluates on the
held-out test set, and serializes the 6,976-feature sparse TF-IDF + domain
flag models (non-neural):
  - 12. LightGBM (Sparse TF-IDF)
  - 13. XGBoost (Sparse TF-IDF)
  - 14. LightGBM + XGBoost (Sparse 65/35)

Updates model_registry.json, benchmark_test_results.csv,
benchmark_validation_results.csv, per_class_metrics.csv, and
best_model_confusion_matrix.png with exact measured numbers.
"""

import gc
import os
import sys
import time
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_recall_fscore_support, confusion_matrix,
)
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.inference_pipeline import SPARSE_ENG_NUMERIC, build_sparse_raw_frame

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(MODEL_DIR, "preprocessors")
BENCH_DIR = os.path.join(BASE_DIR, "outputs", "benchmarks")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "figures", "models")


def make_sparse_ct() -> ColumnTransformer:
    """Create the untrained sparse TF-IDF + domain preprocessor."""
    return ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), SPARSE_ENG_NUMERIC),
        ("ing", TfidfVectorizer(
            max_features=5000, min_df=2, max_df=0.98,
            ngram_range=(1, 2), sublinear_tf=True,
            strip_accents="unicode", dtype=np.float32,
        ), "ingredients_text"),
        ("add", CountVectorizer(
            binary=True, max_features=350, min_df=2,
            token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
        ), "additives_tags"),
        ("cat", CountVectorizer(
            binary=True, max_features=650, min_df=2,
            token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
        ), "categories_tags"),
        ("pname", TfidfVectorizer(
            max_features=1000, min_df=3,
            ngram_range=(1, 2), sublinear_tf=True,
            strip_accents="unicode", dtype=np.float32,
        ), "product_name"),
    ], sparse_threshold=1.0)


def build_lgbm() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=800,
        num_leaves=63,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_samples=15,
        max_bin=127,
        random_state=42,
        n_jobs=12,
        verbose=-1,
    )


def build_xgb(device: str = "cpu") -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=700,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        max_bin=128,
        tree_method="hist",
        device=device,
        n_jobs=12,
        eval_metric="mlogloss",
        random_state=42,
    )


def upsert_rows(csv_path: str, key_col: str, keys_to_replace: set[str], new_rows: list[dict]) -> pd.DataFrame:
    df_existing = pd.read_csv(csv_path)
    df_kept = df_existing[~df_existing[key_col].isin(keys_to_replace)].copy()
    df_updated = pd.concat([df_kept, pd.DataFrame(new_rows)], ignore_index=True)
    df_updated.to_csv(csv_path, index=False)
    return df_updated


def main():
    print("=" * 78)
    print("  SPARSE TF-IDF + DOMAIN PIPELINE (MODELS 12, 13 & 14)")
    print("=" * 78)

    df = pd.read_csv(os.path.join(DATA_DIR, "nova_cleaned_final.csv"), dtype={"code": str})
    test_meta = pd.read_csv(os.path.join(DATA_DIR, "test_metadata.csv"), dtype={"code": str})
    groups_train = np.load(os.path.join(DATA_DIR, "groups_train.npy"))

    is_test = df["code"].isin(set(test_meta["code"])).values
    train_df = df[~is_test].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)

    assert len(train_df) == len(groups_train), f"Mismatch train={len(train_df)} vs groups={len(groups_train)}"
    print(f"Split verified -> Train: {len(train_df):,} | Test: {len(test_df):,}")

    X_tr_raw = build_sparse_raw_frame(train_df)
    X_te_raw = build_sparse_raw_frame(test_df)
    y_tr = train_df["nova_group"].values.astype(int)
    y_te = test_df["nova_group"].values.astype(int)

    # 1. Leak-free 5-fold StratifiedGroupKFold CV on train_df
    print("\n1) Running 5-Fold StratifiedGroupKFold CV (preprocessor fitted per fold)...")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    LGB_NAME = "12. LightGBM (Sparse TF-IDF)"
    XGB_NAME = "13. XGBoost (Sparse TF-IDF)"
    BLEND_NAME = "14. LightGBM + XGBoost (Sparse 65/35)"
    LGB_W = 0.65

    cv_stats = {
        LGB_NAME: {"acc": [], "mf1": [], "wf1": []},
        XGB_NAME: {"acc": [], "mf1": [], "wf1": []},
        BLEND_NAME: {"acc": [], "mf1": [], "wf1": []},
    }

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_tr_raw, y_tr, groups=groups_train), start=1):
        t_fold = time.time()
        ct_f = make_sparse_ct()
        X_f_tr = ct_f.fit_transform(X_tr_raw.iloc[tr_idx]).astype(np.float32).tocsr()
        X_f_va = ct_f.transform(X_tr_raw.iloc[va_idx]).astype(np.float32).tocsr()
        y_f_tr, y_f_va = y_tr[tr_idx], y_tr[va_idx]

        m_lgb = build_lgbm()
        m_lgb.fit(X_f_tr, y_f_tr)
        prob_lgb = np.asarray(m_lgb.predict_proba(X_f_va))
        p_lgb = np.argmax(prob_lgb, axis=1) + 1

        m_xgb = build_xgb("cpu")
        m_xgb.fit(X_f_tr, y_f_tr - 1)
        prob_xgb = np.asarray(m_xgb.predict_proba(X_f_va))
        p_xgb = np.argmax(prob_xgb, axis=1) + 1

        prob_blend = LGB_W * prob_lgb + (1.0 - LGB_W) * prob_xgb
        p_blend = np.argmax(prob_blend, axis=1) + 1

        for mname, pr in [(LGB_NAME, p_lgb), (XGB_NAME, p_xgb), (BLEND_NAME, p_blend)]:
            cv_stats[mname]["acc"].append(accuracy_score(y_f_va, pr) * 100)
            cv_stats[mname]["mf1"].append(f1_score(y_f_va, pr, average="macro"))
            cv_stats[mname]["wf1"].append(f1_score(y_f_va, pr, average="weighted"))

        print(
            f"  Fold {fold}/5 ({time.time() - t_fold:.1f}s) | "
            f"LGBM={cv_stats[LGB_NAME]['acc'][-1]:.2f}% | "
            f"XGB={cv_stats[XGB_NAME]['acc'][-1]:.2f}% | "
            f"Blend={cv_stats[BLEND_NAME]['acc'][-1]:.2f}%"
        )
        del ct_f, X_f_tr, X_f_va, m_lgb, m_xgb
        gc.collect()

    val_rows = []
    for name, s in cv_stats.items():
        val_rows.append({
            "Model": name,
            "Val Accuracy Mean (%)": round(float(np.mean(s["acc"])), 2),
            "Val Accuracy Std": round(float(np.std(s["acc"])), 2),
            "Val Macro F1 Mean": round(float(np.mean(s["mf1"])), 4),
            "Val Macro F1 Std": round(float(np.std(s["mf1"])), 4),
            "Val Weighted F1 Mean": round(float(np.mean(s["wf1"])), 4),
        })
        print(f"CV Summary -> {name}: Acc={val_rows[-1]['Val Accuracy Mean (%)']}% ± {val_rows[-1]['Val Accuracy Std']} | Macro-F1={val_rows[-1]['Val Macro F1 Mean']:.4f}")

    # 2. Fit final sparse preprocessor + full train models
    print("\n2) Fitting final preprocessor & training Models 12, 13, 14 on full train split...")
    ct_final = make_sparse_ct()
    X_tr = ct_final.fit_transform(X_tr_raw).astype(np.float32).tocsr()
    X_te = ct_final.transform(X_te_raw).astype(np.float32).tocsr()
    print(f"Final sparse feature matrix: Train={X_tr.shape} | Test={X_te.shape}")

    preproc_path = os.path.join(PREPROC_DIR, "sparse_tfidf_preprocessor.joblib")
    joblib.dump(ct_final, preproc_path, compress=3)

    specs = [
        (LGB_NAME, "12_lightgbm_sparse_tfidf.joblib", build_lgbm(), 0),
        (XGB_NAME, "13_xgboost_sparse_tfidf.joblib", build_xgb("cpu"), 1),
    ]

    test_rows = []
    per_cls_rows = []
    reg_updates = {}
    probs_cache = {}
    times_cache = {}
    sizes_cache = {}

    def _record_test(m_name: str, probs: np.ndarray, train_s: float, inf_ms: float, size_mb: float, reg_cfg: dict):
        preds = np.argmax(probs, axis=1) + 1
        acc = accuracy_score(y_te, preds) * 100
        mf1 = f1_score(y_te, preds, average="macro")
        wf1 = f1_score(y_te, preds, average="weighted")
        auc = roc_auc_score(y_te, probs, multi_class="ovr")
        adj = (np.abs(y_te - preds) <= 1).mean() * 100
        sev = (((y_te == 1) & (preds == 4)) | ((y_te == 4) & (preds == 1))).mean() * 100
        errs = int((y_te != preds).sum())
        print(f"TEST -> {m_name}: Acc={acc:.2f}% | Macro-F1={mf1:.4f} | AUC={auc:.4f} | Adj={adj:.2f}% | Severe={sev:.2f}% | Errors={errs} | Train={train_s:.1f}s | Inf={inf_ms:.1f}ms | Size={size_mb:.2f}MB")
        test_rows.append({
            "Model": m_name,
            "Test Accuracy (%)": round(acc, 2),
            "Test Macro F1": round(mf1, 4),
            "Test Weighted F1": round(wf1, 4),
            "Test ROC-AUC (OvR)": round(auc, 4),
            "Adjacent Acc (±1 NOVA %)": round(adj, 2),
            "Severe Error (1<->4 %)": round(sev, 2),
            "Training Time (s)": round(train_s, 2),
            "Inference Time (ms)": round(inf_ms, 2),
            "Model Size (MB)": round(size_mb, 3),
        })
        prec, rec, f1c, sup = precision_recall_fscore_support(y_te, preds, labels=[1, 2, 3, 4])
        for cls, pr, rc, f1v, sp in zip([1, 2, 3, 4], prec, rec, f1c, sup):
            per_cls_rows.append({
                "Model": m_name,
                "NOVA_Group": cls,
                "Precision": round(float(pr), 4),
                "Recall": round(float(rc), 4),
                "F1_Score": round(float(f1v), 4),
                "Support": int(sp),
            })
        reg_cfg["test_macro_f1"] = round(mf1, 4)
        reg_cfg["test_accuracy"] = round(acc, 2)
        reg_updates[m_name] = reg_cfg
        return mf1, acc, preds

    best_score = (-1.0, -1.0)
    best_preds = None

    for name, fname, est, offset in specs:
        t0 = time.time()
        est.fit(X_tr, y_tr - offset)
        train_s = time.time() - t0

        if hasattr(est, "get_booster"):
            est.set_params(device="cpu")
            est.get_booster().set_param({"device": "cpu"})

        model_path = os.path.join(MODEL_DIR, fname)
        joblib.dump(est, model_path, compress=3)
        size_mb = os.path.getsize(model_path) / (1024 * 1024)

        t_inf = time.time()
        probs = np.asarray(est.predict_proba(X_te))
        inf_ms = (time.time() - t_inf) * 1000.0
        probs_cache[name] = probs
        times_cache[name] = (train_s, inf_ms)
        sizes_cache[name] = size_mb

        mf1, acc, preds = _record_test(name, probs, train_s, inf_ms, size_mb, {
            "file": fname,
            "path": model_path,
            "scaled_input": False,
            "sparse_input": True,
            "xgb_label_offset": offset,
        })
        if (mf1, acc) > best_score:
            best_score = (mf1, acc)
            best_preds = (name, preds, acc, mf1)

    # 2b. Evaluate Sparse Tree Ensemble (65/35 LightGBM + XGBoost)
    probs_blend = LGB_W * probs_cache[LGB_NAME] + (1.0 - LGB_W) * probs_cache[XGB_NAME]
    mf1_b, acc_b, preds_b = _record_test(
        BLEND_NAME,
        probs_blend,
        times_cache[LGB_NAME][0] + times_cache[XGB_NAME][0],
        times_cache[LGB_NAME][1] + times_cache[XGB_NAME][1],
        sizes_cache[LGB_NAME] + sizes_cache[XGB_NAME],
        {
            "file": "12_lightgbm_sparse_tfidf.joblib",
            "lgb_model": LGB_NAME,
            "xgb_model": XGB_NAME,
            "lgb_weight": LGB_W,
            "path": os.path.join(MODEL_DIR, "12_lightgbm_sparse_tfidf.joblib"),
            "scaled_input": False,
            "sparse_input": True,
            "sparse_tree_blend": True,
            "xgb_label_offset": 0,
        },
    )
    if (mf1_b, acc_b) > best_score:
        best_score = (mf1_b, acc_b)
        best_preds = (BLEND_NAME, preds_b, acc_b, mf1_b)

    # 3. Update registry, benchmark CSVs, per_class_metrics, and confusion matrix plot
    replace_names = {r["Model"] for r in test_rows}
    upsert_rows(os.path.join(BENCH_DIR, "benchmark_test_results.csv"), "Model", replace_names, test_rows)
    upsert_rows(os.path.join(BENCH_DIR, "benchmark_validation_results.csv"), "Model", replace_names, val_rows)
    upsert_rows(os.path.join(BENCH_DIR, "per_class_metrics.csv"), "Model", replace_names, per_cls_rows)

    reg_path = os.path.join(MODEL_DIR, "model_registry.json")
    with open(reg_path, "r", encoding="utf-8") as f:
        reg = json.load(f)
    for k, v in reg["models"].items():
        if "file" not in v:
            v["file"] = os.path.basename(v["path"])
        v.setdefault("sparse_input", False)
    reg["models"].update(reg_updates)
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=4)

    cm_json_path = os.path.join(BENCH_DIR, "confusion_matrices.json")
    cm_dict = {}
    if os.path.exists(cm_json_path):
        with open(cm_json_path, "r", encoding="utf-8") as f:
            cm_dict = json.load(f)
    cm_dict[LGB_NAME] = confusion_matrix(y_te, np.argmax(probs_cache[LGB_NAME], axis=1) + 1, labels=[1, 2, 3, 4]).tolist()
    cm_dict[XGB_NAME] = confusion_matrix(y_te, np.argmax(probs_cache[XGB_NAME], axis=1) + 1, labels=[1, 2, 3, 4]).tolist()
    cm_dict[BLEND_NAME] = confusion_matrix(y_te, preds_b, labels=[1, 2, 3, 4]).tolist()
    with open(cm_json_path, "w", encoding="utf-8") as f:
        json.dump(cm_dict, f, indent=4)

    if best_preds is not None:
        b_name, b_y_pred, b_acc, b_mf1 = best_preds
        cm = confusion_matrix(y_te, b_y_pred, labels=[1, 2, 3, 4])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[1, 2, 3, 4], yticklabels=[1, 2, 3, 4], ax=axes[0])
        axes[0].set_title(f"{b_name} — Counts (Acc: {b_acc:.2f}%)", fontweight="bold")
        axes[0].set_xlabel("Predicted NOVA Group")
        axes[0].set_ylabel("True NOVA Group")
        sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Greens", xticklabels=[1, 2, 3, 4], yticklabels=[1, 2, 3, 4], ax=axes[1])
        axes[1].set_title(f"{b_name} — Row Normalized % (Macro-F1: {b_mf1:.4f})", fontweight="bold")
        axes[1].set_xlabel("Predicted NOVA Group")
        axes[1].set_ylabel("True NOVA Group")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "best_model_confusion_matrix.png"), dpi=300)
        plt.close()

    print("\nAll sparse models, CV metrics, test benchmarks, and confusion matrix saved cleanly!")


if __name__ == "__main__":
    main()
