# NOVA Food Processing Group Prediction (`1–4`)

End-to-end multimodal machine learning system for classifying packaged food products into **NOVA processing groups (1–4)** using package-printed nutrition facts, additives, ingredients text, and product category metadata.

---

## Key Results (Held-Out Test Set, `N = 28,173`)

- **Champion Model:** `12. LightGBM (Sparse TF-IDF)` (**6,976 sparse TF-IDF + domain features**, non-neural)
  - **Test Accuracy:** **98.54%** (`411` errors out of `28,173`)
  - **Test Macro-F1:** **0.9871** (5-Fold Group CV: `0.9854` / `98.31% ± 0.12%`)
  - **One-vs-Rest ROC-AUC:** **0.9993**
  - **Adjacent Accuracy (±1 NOVA):** **99.23%** | **Severe Error (`1 ↔ 4`):** **0.15%**
- **Runner-Up Sparse Blend:** `14. LightGBM + XGBoost (Sparse 65/35)` — **98.52%** Test Accuracy / **0.9868** Macro-F1
- **11-Model Dense SVD Champion:** `09. LightGBM` (125 features) — **97.26%** Test Accuracy / **0.9764** Macro-F1

Full 14-model non-neural metrics and per-class precision/recall/F1 are recorded in:
- [`outputs/benchmarks/benchmark_test_results.csv`](outputs/benchmarks/benchmark_test_results.csv)
- [`outputs/benchmarks/benchmark_validation_results.csv`](outputs/benchmarks/benchmark_validation_results.csv)
- [`outputs/benchmarks/per_class_metrics.csv`](outputs/benchmarks/per_class_metrics.csv)
- Technical Report (LaTeX source + `images/`): [`docs/latex_report/main.tex`](docs/latex_report/main.tex)

---

## Dataset Provenance

- **Source:** Open Food Facts (`openfoodfacts-mongodbdump`, 4,950,000 scanned documents)
- **Download Date:** 22 November 2026
- **Licence:** Open Database License (**ODbL v1.0**) — [https://world.openfoodfacts.org](https://world.openfoodfacts.org)
- **Final Cleaned Dataset:** `140,864` unique products (`112,691` Train / `28,173` Test; `G1=32,700`, `G2=8,164`, `G3=44,000`, `G4=56,000`) split via group-aware `StratifiedGroupKFold(n_splits=5)` on normalized `product_name` and distinctive `ingredients_text` (`0` overlapping product groups between train and test). `nutriscore_grade` is excluded to prevent indirect label leakage.

---

## Project Structure

```text
Project/
├── app.py                              # Interactive Streamlit UI (Live Predictor, Batch CSV, Benchmarks, Extra Analysis)
├── requirements.txt                    # Python dependencies (non-neural ML stack)
├── README.md                           # Setup & execution guide
├── docs/
│   ├── Topic1_Prediction_of_NOVA_Group.pdf
│   ├── ML project.pdf
│   └── latex_report/                   # Ready-to-compile Overleaf/pdflatex LaTeX report + images/ folder
│       ├── main.tex
│       └── images/                     # All 16 EDA, Model Benchmark & Extra Analysis PNG figures
├── src/
│   ├── filter_dataset.py               # Step 1: Stream MongoDB BSON archive -> vetted balanced CSV (140,864 rows)
│   ├── eda_and_preprocess.py           # Step 2–3: EDA plots, group-aware 80/20 split, 125 SVD features
│   ├── train_and_benchmark.py          # Step 4: Tune & benchmark Dense Models 01–11 (5-fold CV + holdout test)
│   ├── extra_analysis.py               # Step 5: Activity A (Ablation), E (Error/Noise Audit), F (Interpretability & 2D map)
│   ├── train_sparse_models.py          # Step 6: 6,976-feature Sparse TF-IDF + Domain GBDTs & 65/35 Blend (Models 12–14)
│   ├── inference_pipeline.py           # Shared zero-drift preprocessing & inference engine (dense SVD + sparse GBDT)
│   ├── generate_latex_report.py        # Generates docs/latex_report/main.tex + copies all figures to images/
│   └── models/                         # Standalone per-model .py training scripts (decision_tree.py, lightgbm_sparse.py, ...)
├── dataset/
│   ├── raw/                            # Raw Open Food Facts MongoDB dump (user-supplied)
│   └── processed/                      # Cleaned CSVs, train/test splits, metadata JSONs
├── models/                             # Serialized Models 01–13 (.joblib) + model_registry.json (no neural networks)
│   └── preprocessors/                  # Train-fitted imputer, scaler, TF-IDF/SVD & sparse ColumnTransformers
└── outputs/
    ├── benchmarks/                     # Benchmark CSVs & confusion matrices JSON
    ├── extra_analysis/                 # Ablation, error audit, permutation importance CSVs
    └── figures/                        # High-resolution PNG plots (eda/, models/, extra_analysis/)
```

---

## Environment Setup

Verified on **Python 3.12** (Windows 11, NVIDIA CUDA optional for GPU XGBoost/CatBoost):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Exact Run Order

All pre-trained models and outputs are already included so you can launch the UI immediately, or reproduce every step in order:

```bash
# 1. (Optional — requires raw 94 GB MongoDB archive in dataset/raw/)
python src/filter_dataset.py

# 2. EDA, zero-leakage group-aware 80/20 split & 125-feature preprocessing
python src/eda_and_preprocess.py

# 3. Hyperparameter tuning, 5-fold CV & benchmark for Dense Models 01–11
python src/train_and_benchmark.py

# 4. Extra Analysis (Activity A: Ablation, E: Error Analysis, F: Permutation Importance & 2D Clustering)
python src/extra_analysis.py

# 5. Sparse TF-IDF + domain LightGBM, XGBoost & 65/35 Blend (Models 12–14)
python src/train_sparse_models.py

# 6. (Optional) Regenerate LaTeX Report & Images Folder
python src/generate_latex_report.py

# 7. Launch the Interactive Streamlit Dashboard
streamlit run app.py
```
