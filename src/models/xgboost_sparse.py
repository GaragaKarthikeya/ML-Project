"""13. XGBoost (Sparse 6,976 TF-IDF + Domain) -> models/13_xgboost_sparse_tfidf.joblib"""

import xgboost as xgb
from src.models._runner import run_sparse_model

MODEL_NAME = "13. XGBoost (Sparse TF-IDF)"
OUTPUT_FILE = "13_xgboost_sparse_tfidf.joblib"


def build_model():
    return xgb.XGBClassifier(
        n_estimators=700,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        max_bin=128,
        tree_method="hist",
        device="cpu",
        n_jobs=12,
        eval_metric="mlogloss",
        random_state=42,
    )


if __name__ == "__main__":
    run_sparse_model(MODEL_NAME, build_model(), OUTPUT_FILE, is_xgb=True)
