"""01. Baseline (Majority Class) -> models/01_baseline_majority.joblib"""

from sklearn.dummy import DummyClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "01. Baseline (Majority Class)"
OUTPUT_FILE = "01_baseline_majority.joblib"


def build_model():
    return DummyClassifier(strategy="most_frequent")


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
