"""12. LightGBM (Sparse 6,976 TF-IDF + Domain) -> models/12_lightgbm_sparse_tfidf.joblib"""

import lightgbm as lgb
from src.models._runner import run_sparse_model

MODEL_NAME = "12. LightGBM (Sparse TF-IDF)"
OUTPUT_FILE = "12_lightgbm_sparse_tfidf.joblib"


def build_model():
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


if __name__ == "__main__":
    run_sparse_model(MODEL_NAME, build_model(), OUTPUT_FILE, is_xgb=False)
