"""06. AdaBoost -> models/06_adaboost.joblib"""

from sklearn.ensemble import AdaBoostClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "06. AdaBoost"
OUTPUT_FILE = "06_adaboost.joblib"


def build_model():
    return AdaBoostClassifier(n_estimators=80, learning_rate=0.4, random_state=42)


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
