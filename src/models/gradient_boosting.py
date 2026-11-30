"""07. Gradient Boosting (sklearn) -> models/07_gradient_boosting_sklearn.joblib"""

from sklearn.ensemble import GradientBoostingClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "07. Gradient Boosting (sklearn)"
OUTPUT_FILE = "07_gradient_boosting_sklearn.joblib"


def build_model():
    return GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        max_features="sqrt",
        random_state=42,
    )


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
