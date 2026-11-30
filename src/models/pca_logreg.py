"""05. PCA + Classifier (With PCA) -> models/05_pca_logreg_pipeline.joblib"""

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.models._runner import run_dense_model

MODEL_NAME = "05. PCA + Classifier (With PCA)"
OUTPUT_FILE = "05_pca_logreg_pipeline.joblib"
N_PCA_95 = 91  # Components explaining >= 95% cumulative variance on X_train_scaled


def build_model():
    return Pipeline([
        ("pca", PCA(n_components=N_PCA_95, random_state=42)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=True)
