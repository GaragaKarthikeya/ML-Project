"""09. LightGBM (Dense 125-SVD) -> models/09_lightgbm.joblib"""

import lightgbm as lgb
from src.models._runner import run_dense_model

MODEL_NAME = "09. LightGBM"
OUTPUT_FILE = "09_lightgbm.joblib"


def build_model():
    return lgb.LGBMClassifier(
        n_estimators=450,
        learning_rate=0.06,
        max_depth=9,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
