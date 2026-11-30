"""11. Soft Voting Ensemble (Bonus) -> models/11_soft_voting_ensemble.joblib"""

import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "11. Soft Voting Ensemble (Bonus)"
OUTPUT_FILE = "11_soft_voting_ensemble.joblib"


def build_model():
    rf = RandomForestClassifier(
        n_estimators=160, max_depth=28, min_samples_leaf=1, n_jobs=4, random_state=42
    )
    lgbm = lgb.LGBMClassifier(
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
    cb = CatBoostClassifier(
        iterations=450,
        learning_rate=0.08,
        depth=7,
        allow_writing_files=False,
        verbose=0,
        random_seed=42,
    )
    return VotingClassifier(
        estimators=[("rf", rf), ("lgbm", lgbm), ("cb", cb)],
        voting="soft",
    )


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
