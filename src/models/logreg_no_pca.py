"""04. Classifier Without PCA (LogReg) -> models/04_logreg_no_pca.joblib"""

from sklearn.linear_model import LogisticRegression
from src.models._runner import run_dense_model

MODEL_NAME = "04. Classifier Without PCA (LogReg)"
OUTPUT_FILE = "04_logreg_no_pca.joblib"


def build_model():
    return LogisticRegression(max_iter=1000, C=1.0, random_state=42)


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=True)
