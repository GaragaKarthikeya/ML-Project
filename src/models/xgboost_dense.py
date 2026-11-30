"""08. XGBoost (NVIDIA CUDA) -> models/08_xgboost.joblib"""

import xgboost as xgb
from src.models._runner import run_dense_model

MODEL_NAME = "08. XGBoost (NVIDIA CUDA)"
OUTPUT_FILE = "08_xgboost.joblib"


def build_model():
    return xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.06,
        max_depth=8,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        device="cuda",
        random_state=42,
        eval_metric="mlogloss",
    )


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False, is_xgb=True)
