"""10. CatBoost (NVIDIA GPU) -> models/10_catboost.joblib"""

from catboost import CatBoostClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "10. CatBoost (NVIDIA GPU)"
OUTPUT_FILE = "10_catboost.joblib"


def build_model():
    return CatBoostClassifier(
        iterations=500,
        learning_rate=0.08,
        depth=7,
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.4,
        allow_writing_files=False,
        verbose=0,
        random_seed=42,
    )


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
