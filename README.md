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
│   ├── filter_dataset.py               # Step 1: Filter the raw archive into a quota-sampled dataset
│   ├── eda_and_preprocess.py           # Step 2–3: EDA plots, group-aware 80/20 split, 125 SVD features
│   ├── train_and_benchmark.py          # Step 4: Tune & benchmark Dense Models 01–11 (5-fold CV + holdout test)
│   ├── extra_analysis.py               # Step 5: Activity A (Ablation), E (Error/Noise Audit), F (Interpretability & 2D map)
│   ├── train_sparse_models.py          # Step 6: 6,976-feature Sparse TF-IDF + Domain GBDTs & 65/35 Blend (Models 12–14)
│   ├── inference_pipeline.py           # Shared zero-drift preprocessing & inference engine (dense SVD + sparse GBDT)
│   └── generate_latex_report.py        # Generates docs/latex_report/main.tex + copies all figures to images/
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

Run these commands from the repository root with **Python 3.12**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first command creates an isolated Python environment, the second activates it, and the third installs the project's Python packages. On macOS or Linux, activate the environment with `source .venv/bin/activate`.

### CPU and GPU requirements

**No GPU is required.** The Streamlit app uses the saved models on CPU, and the retraining commands below also run on CPU. A CUDA installation is unnecessary for this workflow.

| Model or experiment | Original training setting | Current training setting |
|---|---|---|
| Dense XGBoost (model 08) and the XGBoost feature ablation | NVIDIA GPU (`device="cuda"`) | CPU (`device="cpu"`) |
| Dense CatBoost (model 10) | NVIDIA GPU (`task_type="GPU"`) | CPU (`task_type="CPU"`) |
| Sparse XGBoost (model 13) | CPU | CPU |

The saved benchmark keeps the original CUDA/GPU model names so the published results can be traced to the original run. Retraining on CPU can change scores and training times.

---

## Launch the app with the saved models

After setup, start the Streamlit dashboard from the repository root.

```bash
streamlit run app.py
```

The app loads the saved models and preprocessors for single-product prediction and batch CSV scoring. Its benchmark tab displays the saved results on the original held-out test set.

## Reproduce the training and analysis

Start with the included `dataset/processed/nova_cleaned_final.csv` and run these commands from the repository root in order. Retraining updates the saved models, metrics, and figures.

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/eda_and_preprocess.py` | Reads the cleaned CSV, creates the EDA figures and the group-aware 80/20 split, and writes the dense feature CSVs and fitted preprocessors. The feature CSVs are generated locally. |
| 2 | `python src/train_and_benchmark.py` | Tunes and trains the 11 dense models, then writes the held-out scores, per-class metrics, confusion matrices, and benchmark figures. |
| 3 | `python src/extra_analysis.py` | Runs the feature ablation, error analysis, and interpretability experiments (A, E, and F) using the dense models. Writes their tables and charts. |
| 4 | `python src/train_sparse_models.py` | Fits the sparse TF-IDF preprocessor, trains LightGBM and XGBoost, and evaluates those two models and their 65/35 blend. Adds their results to the benchmark files. |
| 5 | `python src/generate_latex_report.py` | Reads the saved results and regenerates `docs/latex_report/main.tex` and its figures. |

### Optional raw-data extraction

To start before the included cleaned CSV, install the BSON reader with `python -m pip install pymongo`. Put the uncompressed MongoDB archive at `dataset/raw/openfoodfacts-mongodbdump/openfoodfacts-mongodbdump` and run `python src/filter_dataset.py`. It filters the archive, writes the cleaned CSV and filtering summary, and prepares the input for Step 1 above.

## Build the PDF report

From the repository root, run the following commands with a LaTeX distribution that provides `pdflatex`:

```text
cd docs/latex_report
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The first command moves into the directory containing the source and its `images/` folder. The first LaTeX pass builds the document and records cross-references. The second resolves those references. Submit the resulting `docs/latex_report/main.pdf`.
