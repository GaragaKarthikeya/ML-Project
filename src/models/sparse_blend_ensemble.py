"""14. LightGBM + XGBoost (Sparse 65/35 Blend) — evaluates saved models 12 & 13."""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.inference_pipeline import build_sparse_raw_frame

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(MODEL_DIR, "preprocessors")

MODEL_NAME = "14. LightGBM + XGBoost (Sparse 65/35)"
LGB_WEIGHT = 0.65


def evaluate_sparse_blend():
    """Load saved sparse LightGBM (12) + XGBoost (13) and compute 65/35 blend."""
    df = pd.read_csv(os.path.join(DATA_DIR, "nova_cleaned_final.csv"), dtype={"code": str})
    test_meta = pd.read_csv(os.path.join(DATA_DIR, "test_metadata.csv"), dtype={"code": str})
    test_df = df[df["code"].isin(set(test_meta["code"]))].reset_index(drop=True)

    ct = joblib.load(os.path.join(PREPROC_DIR, "sparse_tfidf_preprocessor.joblib"))
    X_te = ct.transform(build_sparse_raw_frame(test_df)).astype(np.float32).tocsr()
    y_test = test_df["nova_group"].values.astype(int)

    lgb_model = joblib.load(os.path.join(MODEL_DIR, "12_lightgbm_sparse_tfidf.joblib"))
    xgb_model = joblib.load(os.path.join(MODEL_DIR, "13_xgboost_sparse_tfidf.joblib"))

    probs = LGB_WEIGHT * np.asarray(lgb_model.predict_proba(X_te)) + (1.0 - LGB_WEIGHT) * np.asarray(xgb_model.predict_proba(X_te))
    preds = np.argmax(probs, axis=1) + 1
    acc = accuracy_score(y_test, preds) * 100
    mf1 = f1_score(y_test, preds, average="macro")
    auc = roc_auc_score(y_test, probs, multi_class="ovr")
    print(f"[{MODEL_NAME}] Test Acc={acc:.2f}% | Macro-F1={mf1:.4f} | ROC-AUC={auc:.4f}")
    return preds, probs


if __name__ == "__main__":
    evaluate_sparse_blend()
