"""Shared runner helpers for standalone per-model training scripts."""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(MODEL_DIR, "preprocessors")


def run_dense_model(
    model_name: str,
    model,
    output_filename: str,
    scaled: bool = False,
    is_xgb: bool = False,
    run_cv: bool = True,
):
    """Train, optionally 5-fold CV, evaluate on holdout test split, and save .joblib."""
    x_tr_file = "X_train_scaled.csv" if scaled else "X_train.csv"
    x_te_file = "X_test_scaled.csv" if scaled else "X_test.csv"

    X_train = pd.read_csv(os.path.join(DATA_DIR, x_tr_file), dtype=np.float32)
    X_test = pd.read_csv(os.path.join(DATA_DIR, x_te_file), dtype=np.float32)
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).values.ravel()
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).values.ravel()
    groups_train = np.load(os.path.join(DATA_DIR, "groups_train.npy"))

    y_fit = (y_train - 1) if is_xgb else y_train

    if run_cv:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        cv_out = cross_validate(
            model, X_train, y_fit, groups=groups_train, cv=cv,
            scoring={"acc": "accuracy", "macro_f1": "f1_macro"}, n_jobs=1,
        )
        print(
            f"[{model_name}] 5-Fold Group CV: "
            f"Acc={np.mean(cv_out['test_acc'])*100:.2f}% | "
            f"Macro-F1={np.mean(cv_out['test_macro_f1']):.4f}"
        )

    model.fit(X_train, y_fit)
    os.makedirs(MODEL_DIR, exist_ok=True)
    out_path = os.path.join(MODEL_DIR, output_filename)
    joblib.dump(model, out_path)

    preds = np.asarray(model.predict(X_test)).ravel() + (1 if is_xgb else 0)
    probs = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    acc = accuracy_score(y_test, preds) * 100
    mf1 = f1_score(y_test, preds, average="macro")
    auc = roc_auc_score(y_test, probs, multi_class="ovr") if probs is not None else float("nan")
    print(f"[{model_name}] Test Acc={acc:.2f}% | Macro-F1={mf1:.4f} | ROC-AUC={auc:.4f}")
    print(f"Saved model -> {out_path}")
    return model


def run_sparse_model(model_name: str, model, output_filename: str, is_xgb: bool = False):
    """Train on the 6,976-feature sparse TF-IDF + domain pipeline and save .joblib."""
    from src.inference_pipeline import build_sparse_raw_frame
    from src.train_sparse_models import make_sparse_ct

    df = pd.read_csv(os.path.join(DATA_DIR, "nova_cleaned_final.csv"), dtype={"code": str})
    test_meta = pd.read_csv(os.path.join(DATA_DIR, "test_metadata.csv"), dtype={"code": str})
    is_test = df["code"].isin(set(test_meta["code"])).values
    train_df = df[~is_test].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)

    X_tr_raw = build_sparse_raw_frame(train_df)
    X_te_raw = build_sparse_raw_frame(test_df)
    y_train = train_df["nova_group"].values.astype(int)
    y_test = test_df["nova_group"].values.astype(int)

    preproc_path = os.path.join(PREPROC_DIR, "sparse_tfidf_preprocessor.joblib")
    if os.path.exists(preproc_path):
        ct = joblib.load(preproc_path)
        X_tr = ct.transform(X_tr_raw).astype(np.float32).tocsr()
    else:
        ct = make_sparse_ct()
        X_tr = ct.fit_transform(X_tr_raw).astype(np.float32).tocsr()
        os.makedirs(PREPROC_DIR, exist_ok=True)
        joblib.dump(ct, preproc_path, compress=3)
    X_te = ct.transform(X_te_raw).astype(np.float32).tocsr()

    y_fit = (y_train - 1) if is_xgb else y_train
    model.fit(X_tr, y_fit)
    out_path = os.path.join(MODEL_DIR, output_filename)
    joblib.dump(model, out_path, compress=3)

    probs = np.asarray(model.predict_proba(X_te))
    preds = np.argmax(probs, axis=1) + 1
    acc = accuracy_score(y_test, preds) * 100
    mf1 = f1_score(y_test, preds, average="macro")
    auc = roc_auc_score(y_test, probs, multi_class="ovr")
    print(f"[{model_name}] Test Acc={acc:.2f}% | Macro-F1={mf1:.4f} | ROC-AUC={auc:.4f}")
    print(f"Saved model -> {out_path}")
    return model
