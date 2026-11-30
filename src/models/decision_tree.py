"""02. Decision Tree (Tuned) -> models/02_decision_tree_tuned.joblib"""

from sklearn.tree import DecisionTreeClassifier
from src.models._runner import run_dense_model

MODEL_NAME = "02. Decision Tree (Tuned)"
OUTPUT_FILE = "02_decision_tree_tuned.joblib"

# Best params selected via StratifiedGroupKFold GridSearchCV over:
# max_depth in [10, 14, 18, 22], min_samples_leaf in [5, 15], ccp_alpha in [0.0, 0.0002, 0.0005]
BEST_PARAMS = {"ccp_alpha": 0.0, "max_depth": 18, "min_samples_leaf": 5, "random_state": 42}


def build_model():
    return DecisionTreeClassifier(**BEST_PARAMS)


if __name__ == "__main__":
    run_dense_model(MODEL_NAME, build_model(), OUTPUT_FILE, scaled=False)
