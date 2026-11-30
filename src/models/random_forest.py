"""03. Random Forest (Tuned) -> models/03_random_forest_tuned.joblib"""

from sklearn.ensemble import RandomForestClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "03. Random Forest (Tuned)"
OUTPUT_FILE = "03_random_forest_tuned.joblib"

# Best params selected via StratifiedGroupKFold GridSearchCV over:
# max_depth in [20, 28, None], min_samples_leaf in [1, 2]
BEST_PARAMS = {
    "n_estimators": 160,
    "max_depth": 28,
    "min_samples_leaf": 1,
    "n_jobs": 4,
    "random_state": 42,
}


def build_model():
    return RandomForestClassifier(**BEST_PARAMS)


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
