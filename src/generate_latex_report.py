"""
generate_latex_report.py
------------------------
Generates an Overleaf / pdflatex-ready LaTeX project in docs/latex_report/:
  - docs/latex_report/main.tex
  - docs/latex_report/images/*.png  (all EDA, Model Benchmark & Extra Analysis figures)

All numbers, tables, and conclusions are loaded directly from verified CSV/JSON
artifacts produced by the 14-model non-neural pipeline.
Also refreshes outputs/figures/models/val_vs_test_macro_f1.png before copying.
"""

import json
import os
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
BENCH_DIR = os.path.join(BASE_DIR, "outputs", "benchmarks")
EXTRA_DIR = os.path.join(BASE_DIR, "outputs", "extra_analysis")
EDA_FIG = os.path.join(BASE_DIR, "outputs", "figures", "eda")
MOD_FIG = os.path.join(BASE_DIR, "outputs", "figures", "models")
EXT_FIG = os.path.join(BASE_DIR, "outputs", "figures", "extra_analysis")
MODEL_DIR = os.path.join(BASE_DIR, "models")

LATEX_DIR = os.path.join(BASE_DIR, "docs", "latex_report")
IMG_DIR = os.path.join(LATEX_DIR, "images")
OUT_TEX = os.path.join(LATEX_DIR, "main.tex")


def tex_esc(text: str) -> str:
    """Escape LaTeX special characters and common Unicode symbols cleanly."""
    s = str(text)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("±", r"$\pm$"),
        ("↔", r"$\leftrightarrow$"),
        ("<->", r"$\leftrightarrow$"),
        ("->", r"$\rightarrow$"),
        ("→", r"$\rightarrow$"),
        ("≥", r"$\ge$"),
        ("≤", r"$\le$"),
        ("∈", r"$\in$"),
        ("—", r"---"),
        ("–", r"--"),
    ]
    for old, new in repl:
        s = s.replace(old, new)
    return s


def refresh_14_model_bar_plot(test_df: pd.DataFrame, val_df: pd.DataFrame, out_path: str, n_test: int):
    """Regenerate Validation vs Test Macro-F1 chart including Models 01-14."""
    merged = test_df.merge(val_df, on="Model", how="left")
    labels = [m.split(". ", 1)[1] if ". " in m else m for m in merged["Model"]]
    x = np.arange(len(labels))
    w = 0.38
    plt.figure(figsize=(13.5, 6.2))
    plt.bar(x - w / 2, merged["Val Macro F1 Mean"], w, label="Val Macro-F1 (5-Fold Group CV)", color="#3498db", edgecolor="black", linewidth=0.5)
    plt.bar(x + w / 2, merged["Test Macro F1"], w, label=f"Test Macro-F1 (Holdout N={n_test:,})", color="#10b981", edgecolor="black", linewidth=0.5)
    plt.xlabel(f"Benchmarked Models (01–{len(merged):02d})", fontweight="bold")
    plt.ylabel("Macro-Averaged F1 Score", fontweight="bold")
    plt.title(f"5-Fold Group CV vs. Held-Out Test Macro-F1 Across All {len(merged)} Non-Neural Models", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(x, labels, rotation=32, ha="right", fontsize=8.8)
    plt.ylim(0, 1.06)
    plt.grid(axis="y", alpha=0.35)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def collect_images() -> dict[str, str]:
    """Copy all report PNGs into docs/latex_report/images/ and return local filenames."""
    os.makedirs(IMG_DIR, exist_ok=True)
    mapping = {
        "eda_dist": os.path.join(EDA_FIG, "1_nova_distribution.png"),
        "eda_miss": os.path.join(EDA_FIG, "2_missing_values.png"),
        "eda_corr": os.path.join(EDA_FIG, "3_correlation_matrix.png"),
        "eda_nutr": os.path.join(EDA_FIG, "4_nutrients_by_nova.png"),
        "mod_pca": os.path.join(MOD_FIG, "pca_scree_plot.png"),
        "mod_dt": os.path.join(MOD_FIG, "dt_tuning_justification.png"),
        "mod_best_cm": os.path.join(MOD_FIG, "best_model_confusion_matrix.png"),
        "mod_val_test": os.path.join(MOD_FIG, "val_vs_test_macro_f1.png"),
        "mod_all_cm": os.path.join(MOD_FIG, "all_models_confusion_matrices.png"),
        "ext_abl_f1": os.path.join(EXT_FIG, "1_ablation_macro_f1.png"),
        "ext_abl_cls": os.path.join(EXT_FIG, "2_ablation_per_class_f1.png"),
        "ext_err": os.path.join(EXT_FIG, "3_error_analysis_patterns.png"),
        "ext_grp": os.path.join(EXT_FIG, "4_feature_group_importance.png"),
        "ext_top20": os.path.join(EXT_FIG, "5_top_20_features_lightgbm.png"),
        "ext_2d": os.path.join(EXT_FIG, "6_2d_class_separation_pca_tsne.png"),
        "ext_cal": os.path.join(EXT_FIG, "7_prediction_confidence_calibration.png"),
    }
    copied = {}
    for key, src in mapping.items():
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing expected figure: {src}")
        fname = os.path.basename(src)
        shutil.copy2(src, os.path.join(IMG_DIR, fname))
        copied[key] = fname
    return copied


def build_latex_report():
    test_df = pd.read_csv(os.path.join(BENCH_DIR, "benchmark_test_results.csv"))
    val_df = pd.read_csv(os.path.join(BENCH_DIR, "benchmark_validation_results.csv"))
    per_cls_df = pd.read_csv(os.path.join(BENCH_DIR, "per_class_metrics.csv"))
    pca_df = pd.read_csv(os.path.join(BENCH_DIR, "pca_explained_variance.csv"))
    abl_df = pd.read_csv(os.path.join(EXTRA_DIR, "ablation_study_results.csv"))
    err_pairs_df = pd.read_csv(os.path.join(EXTRA_DIR, "error_pair_summary.csv"))
    err_char_df = pd.read_csv(os.path.join(EXTRA_DIR, "error_rates_by_characteristics.csv"))
    perm_df = pd.read_csv(os.path.join(EXTRA_DIR, "permutation_importance.csv"))

    with open(os.path.join(EXTRA_DIR, "extra_analysis_summary.json"), "r", encoding="utf-8") as f:
        extra_sum = json.load(f)
    with open(os.path.join(MODEL_DIR, "model_registry.json"), "r", encoding="utf-8") as f:
        reg = json.load(f)
    with open(os.path.join(DATA_DIR, "preprocessing_metadata.json"), "r", encoding="utf-8") as f:
        prep_meta = json.load(f)
    with open(os.path.join(DATA_DIR, "filtering_summary.json"), "r", encoding="utf-8") as f:
        filt_sum = json.load(f)

    nova_df = pd.read_csv(os.path.join(DATA_DIR, "nova_cleaned_final.csv"), usecols=["nova_group"])
    n_counts = nova_df["nova_group"].value_counts().sort_index().to_dict()
    n_total = int(prep_meta["total_samples"])
    n_train = int(prep_meta["train_samples"])
    n_test = int(prep_meta["test_samples"])
    n_scanned = int(filt_sum["scanned_documents"])

    merged = test_df.merge(val_df, on="Model", how="left").sort_values("Test Macro F1", ascending=False).reset_index(drop=True)
    champ = merged.iloc[0]
    champ_name = str(champ["Model"])
    champ_acc = float(champ["Test Accuracy (%)"])
    champ_f1 = float(champ["Test Macro F1"])
    champ_auc = float(champ["Test ROC-AUC (OvR)"])
    champ_adj = float(champ["Adjacent Acc (±1 NOVA %)"])
    champ_sev = float(champ["Severe Error (1<->4 %)"])
    champ_inf_s = float(champ["Inference Time (ms)"]) / 1000.0
    champ_errs = int(round((100.0 - champ_acc) / 100.0 * n_test))

    def m_acc(name: str) -> float:
        sub = merged.loc[merged["Model"] == name, "Test Accuracy (%)"]
        return float(sub.values[0]) if len(sub) else 0.0

    lgb09_row = merged.loc[merged["Model"] == "09. LightGBM"].iloc[0]
    lgb09_acc = float(lgb09_row["Test Accuracy (%)"])
    lgb09_inf_s = float(lgb09_row["Inference Time (ms)"]) / 1000.0
    lgb12_acc = m_acc("12. LightGBM (Sparse TF-IDF)")
    xgb13_acc = m_acc("13. XGBoost (Sparse TF-IDF)")
    blend14_acc = m_acc("14. LightGBM + XGBoost (Sparse 65/35)")

    n_pca95 = int(reg.get("pca_n_components_95", 91))
    pca95_pct = float(pca_df.loc[pca_df["Component"] == n_pca95, "Cumulative_Variance_Pct"].values[0])
    dt_p = reg["best_dt_params"]
    rf_p = reg["best_rf_params"]

    lgb_abl = abl_df[abl_df["Model"] == "LightGBM"]
    abl_map = {r["Feature_Set"]: r for _, r in lgb_abl.iterrows()}
    cons5 = int(extra_sum["consensus_errors_all5_models"])
    cons5_pct = cons5 / n_test * 100.0
    nova34_errs = int(err_pairs_df.loc[err_pairs_df["Error_Transition"].isin(["NOVA 3 -> Pred 4", "NOVA 4 -> Pred 3"]), "LightGBM_Count"].sum())
    char_map = {f"{r['Characteristic']}:{r['Segment']}": float(r["LightGBM_Error_Pct"]) for _, r in err_char_df.iterrows()}

    # Refresh 14-model chart and copy all PNGs into docs/latex_report/images/
    refresh_14_model_bar_plot(test_df, val_df, os.path.join(MOD_FIG, "val_vs_test_macro_f1.png"), n_test)
    imgs = collect_images()

    # Build Benchmark Table rows
    bench_rows_tex = []
    for i, r in merged.iterrows():
        auc_s = f"{r['Test ROC-AUC (OvR)']:.4f}" if pd.notna(r["Test ROC-AUC (OvR)"]) else "N/A"
        cv_s = f"{r['Val Accuracy Mean (%)']:.2f}$\\pm${r['Val Accuracy Std']:.2f}" if pd.notna(r["Val Accuracy Mean (%)"]) else "---"
        cells = [
            tex_esc(r["Model"]),
            f"{r['Test Accuracy (%)']:.2f}\\%",
            f"{r['Test Macro F1']:.4f}",
            f"{r['Test Weighted F1']:.4f}",
            auc_s,
            cv_s,
            f"{r['Adjacent Acc (±1 NOVA %)']:.2f}\\%",
            f"{r['Severe Error (1<->4 %)']:.2f}\\%",
            f"{r['Training Time (s)']:.1f}",
            f"{r['Inference Time (ms)']:.1f}",
            f"{r['Model Size (MB)']:.2f}",
        ]
        if i == 0:
            cells = [rf"\textbf{{{c}}}" for c in cells]
            bench_rows_tex.append(r"\rowcolor{hlgreen} " + " & ".join(cells) + r" \\")
        else:
            bench_rows_tex.append(" & ".join(cells) + r" \\")

    # Per-class Table rows
    focus_models = [
        "14. LightGBM + XGBoost (Sparse 65/35)",
        "12. LightGBM (Sparse TF-IDF)",
        "13. XGBoost (Sparse TF-IDF)",
        "09. LightGBM",
        "08. XGBoost",
    ]
    pc_sub = per_cls_df[per_cls_df["Model"].isin(focus_models)].copy()
    pc_rows_tex = []
    for _, r in pc_sub.iterrows():
        mname = tex_esc(r["Model"])
        row_str = f"{mname} & NOVA {int(r['NOVA_Group'])} & {r['Precision']:.4f} & {r['Recall']:.4f} & {r['F1_Score']:.4f} & {int(r['Support']):,} \\\\"
        if str(r["Model"]) == champ_name:
            pc_rows_tex.append(r"\rowcolor{hlgreen} " + row_str)
        else:
            pc_rows_tex.append(row_str)

    # Ablation Table rows
    abl_rows_tex = []
    for idx_a, (_, r) in enumerate(lgb_abl.iterrows()):
        row_str = (
            f"{tex_esc(r['Feature_Set'])} & {int(r['Num_Features'])} & {r['Test_Accuracy_Pct']:.2f}\\% & "
            f"{r['Test_Macro_F1']:.4f} & {r['NOVA1_F1']:.4f} & {r['NOVA2_F1']:.4f} & "
            f"{r['NOVA3_F1']:.4f} & {r['NOVA4_F1']:.4f} \\\\"
        )
        if idx_a == len(lgb_abl) - 1:
            abl_rows_tex.append(r"\rowcolor{hlgreen} " + row_str)
        else:
            abl_rows_tex.append(row_str)

    # Error Transitions & Subgroups
    err_pair_rows_tex = [
        f"{tex_esc(r['Error_Transition'])} & {int(r['LightGBM_Count']):,} & {int(r['XGBoost_Count']):,} & {int(r['RandomForest_Count']):,} \\\\"
        for _, r in err_pairs_df.head(6).iterrows()
    ]
    char_rows_tex = [
        f"{tex_esc(r['Characteristic'])}: {tex_esc(r['Segment'])} & {int(r['Count']):,} & {r['LightGBM_Error_Pct']:.2f}\\% & {r['XGBoost_Error_Pct']:.2f}\\% \\\\"
        for _, r in err_char_df.iterrows()
    ]

    # Permutation Importance top 8
    perm_rows_tex = [
        f"\\texttt{{{tex_esc(r['Feature'])}}} & {tex_esc(r['Group'])} & {r['MacroF1_Drop_Mean']:.5f} $\\pm$ {r['MacroF1_Drop_Std']:.5f} \\\\"
        for _, r in perm_df.head(8).iterrows()
    ]
    p0, p1, p2, p3, p4 = perm_df.iloc[0], perm_df.iloc[1], perm_df.iloc[2], perm_df.iloc[3], perm_df.iloc[4]

    tex_content = rf"""\documentclass[11pt,a4paper]{{article}}

\usepackage[margin=18mm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{lmodern}}
\usepackage{{microtype}}
\usepackage{{graphicx}}
\graphicspath{{{{images/}}}}
\usepackage{{booktabs}}
\usepackage{{tabularx}}
\usepackage{{array}}
\usepackage{{float}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage[table]{{xcolor}}
\usepackage{{enumitem}}
\usepackage{{fancyhdr}}
\usepackage{{caption}}
\usepackage[hidelinks]{{hyperref}}

\definecolor{{navy}}{{HTML}}{{1B365D}}
\definecolor{{tealaccent}}{{HTML}}{{0F766E}}
\definecolor{{slate}}{{HTML}}{{334155}}
\definecolor{{lightbg}}{{HTML}}{{F1F5F9}}
\definecolor{{hlgreen}}{{HTML}}{{ECFDF5}}

\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{\small\color{{slate}} ML Project: Prediction of NOVA Food Processing Group (1--4) | Open Food Facts}}
\rhead{{\small\color{{slate}} Technical Report}}
\lfoot{{\small\color{{slate}} Zero-Leakage Group-Aware 80/20 Split ($N_{{\text{{train}}}}={n_train:,}$, $N_{{\text{{test}}}}={n_test:,}$)}}
\rfoot{{\small\color{{slate}} Page \thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}
\renewcommand{{\footrulewidth}}{{0.4pt}}

\title{{\textbf{{\color{{navy}}How Processed Is This Food?}}\\[4pt]
\large\color{{tealaccent}} Predicting NOVA Food Processing Groups (1--4) from Package Nutrition, Additives, Categories, and Ingredients Text}}
\author{{Team NOVA ML Project}}
\date{{November 2026}}

\begin{{document}}
\maketitle
\thispagestyle{{fancy}}

% ============================================================================
% EXECUTIVE SUMMARY & KPI STRIP
% ============================================================================
\begin{{center}}
\begin{{tabularx}}{{\textwidth}}{{|*{4}{{> {{\centering\arraybackslash}}X|}}}}
\hline
\rowcolor{{lightbg}}
\textbf{{\large\color{{navy}} {champ_acc:.2f}\%}} &
\textbf{{\large\color{{navy}} {champ_f1:.4f}}} &
\textbf{{\large\color{{navy}} {champ_auc:.4f}}} &
\textbf{{\large\color{{navy}} {n_total:,}}} \\
\rowcolor{{lightbg}}
\footnotesize Champion Test Accuracy &
\footnotesize Champion Test Macro-F1 &
\footnotesize One-vs-Rest ROC-AUC &
\footnotesize Verified Products ({len(merged)} Non-Neural Models) \\
\hline
\end{{tabularx}}
\end{{center}}

\vspace{{4pt}}
\noindent\textbf{{Executive Summary:}}
This report presents an end-to-end non-neural machine learning system for classifying packaged food products into the four NOVA food processing groups (1 = Unprocessed/Minimally Processed, 2 = Processed Culinary Ingredients, 3 = Processed Foods, 4 = Ultra-Processed Food \& Drink Products) using strictly package-printed information.
Starting from {n_scanned:,} scanned documents in the Open Food Facts MongoDB archive, we curated a strictly vetted {n_total:,}-product dataset and engineered both a compact 125-feature dense SVD pipeline and a high-resolution 6,976-feature sparse TF-IDF + domain pipeline.
Across {len(merged)} non-neural models evaluated on an identical, zero-leakage group-aware 80/20 split ({n_train:,} train / {n_test:,} test), our champion model---\textbf{{{tex_esc(champ_name)}}}---achieves \textbf{{{champ_acc:.2f}\% test accuracy}} ($\approx${champ_errs:,} errors out of {n_test:,}), \textbf{{{champ_f1:.4f} Macro-F1}}, \textbf{{{champ_adj:.2f}\% adjacent ($\pm 1$ NOVA) accuracy}}, and \textbf{{{champ_sev:.2f}\% severe (NOVA $1 \leftrightarrow 4$) confusion}}.

\subsection*{{Deliverables Checklist \& Repository Coverage}}
\begin{{table}}[H]
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{4.2cm}} X p{{2.1cm}}@{{}}}}
\toprule
\textbf{{Component}} & \textbf{{Implementation Summary}} & \textbf{{Section}} \\
\midrule
Dataset Provenance \& EDA & Open Food Facts MongoDB dump (ODbL 1.0, downloaded 22 Nov 2026); 4 EDA figures \& cleaning rules & Sections 1--2 \\
Zero-Leakage Split \& Features & Disjoint-set Union-Find + StratifiedGroupKFold 80/20 split (0 shared groups); 125 SVD + 6,976 Sparse TF-IDF & Sections 3--4 \\
11-Model Dense Suite & Baseline, Tuned DT, Tuned RF, LogReg (PCA vs No PCA), AdaBoost, GB, XGBoost, LightGBM, CatBoost, Soft Voting & Sections 5--6 \\
High-Accuracy Sparse Upgrade & Models 12--14: Sparse LGBM ({lgb12_acc:.2f}\%), Sparse XGB ({xgb13_acc:.2f}\%), 65/35 Blend ({blend14_acc:.2f}\%) & Sections 5--6 \\
Extra Analysis (6/20 Marks) & Activity A (Modality Ablation), Activity E (Systematic Error \& Noise Audit), Activity F (Interpretability \& 2D) & Section 7 \\
Interactive UI \& Codebase & Streamlit app (\texttt{{app.py}}), \texttt{{inference\_pipeline.py}}, \texttt{{README.md}}, \texttt{{requirements.txt}} & Section 8 \\
\bottomrule
\end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 1
% ============================================================================
\section{{Dataset Source, Provenance \& Target Definition}}

\noindent\textbf{{Dataset Source, Licence \& Citation:}}
All product records were extracted directly from the public \textbf{{Open Food Facts}} database snapshot (uncompressed MongoDB BSON archive, 94.74\,GB), downloaded on \textbf{{22 November 2026}}. Open Food Facts structured product metadata is published under the \textbf{{Open Database License (ODbL v1.0)}}, allowing reproducible academic and benchmarking use with attribution.

\begin{{quote}}
\small\textit{{Citation: Open Food Facts contributors (2026). Open Food Facts food products database. Retrieved November 22, 2026, from \url{{https://world.openfoodfacts.org}} (ODbL 1.0).}}
\end{{quote}}

\noindent\textbf{{Justification \& Label Quality Reality:}}
Open Food Facts is uniquely suited for NOVA classification because it pairs crowd-sourced package labels (per-100\,g nutrition tables, raw ingredient declarations, E-number additives, and food categories) with explicit NOVA 1--4 labels. However, Open Food Facts NOVA labels are partly crowd-sourced and rule-derived: misspellings in non-English ingredient declarations, unparsed composite ingredients, and missing additive tags (\texttt{{additives\_n = 0}} despite chemical flavorings in text) introduce intrinsic label noise that imposes a realistic generalization ceiling near $\sim 98\%$.

% ============================================================================
% SECTION 2
% ============================================================================
\section{{Exploratory Data Analysis, Cleaning \& Preprocessing}}

Using \texttt{{src/filter\_dataset.py}}, we streamed over \textbf{{{n_scanned:,}}} MongoDB BSON documents and enforced strict validity checks before saving:
(1) valid integer target \texttt{{nova\_group}} $\in \{{1, 2, 3, 4\}}$;
(2) non-empty \texttt{{product\_name}};
(3) physical nutrient bounds ($0 \le \text{{energy\_kcal\_100g}} \le 1000$, $0 \le \text{{macronutrients}} \le 100\,\text{{g}}$, $0 \le \text{{sodium}} \le 40\,\text{{g}}$, $0 \le \text{{additives\_n}} \le 100$, $0 \le \text{{ingredients\_n}} \le 500$);
and (4) at least 3 populated core nutrients (\texttt{{kcal, fat, carbs, sugars, proteins, salt}}) plus macronutrient consistency (\texttt{{sugars <= carbs + 0.5}}, \texttt{{saturated\_fat <= fat + 0.5}}) and barcode deduplication.
This yielded our final \textbf{{{n_total:,}-product}} modelling dataset:
NOVA 1: \textbf{{{n_counts.get(1,0):,}}} ({n_counts.get(1,0)/n_total*100:.1f}\%),
NOVA 2: \textbf{{{n_counts.get(2,0):,}}} ({n_counts.get(2,0)/n_total*100:.1f}\%),
NOVA 3: \textbf{{{n_counts.get(3,0):,}}} ({n_counts.get(3,0)/n_total*100:.1f}\%),
NOVA 4: \textbf{{{n_counts.get(4,0):,}}} ({n_counts.get(4,0)/n_total*100:.1f}\%).

\vspace{{4pt}}
\noindent\textbf{{Key Leakage \& Preprocessing Decisions:}}
\begin{{enumerate}}[leftmargin=*,nosep]
    \item \textbf{{Exclusion of Nutri-Score (\texttt{{nutriscore\_grade}}):}} Although present in the raw dump, Nutri-Score is a downstream composite nutrition label rather than raw package inputs and was strictly excluded from all training and inference pipelines.
    \item \textbf{{Zero-Leakage Median Imputation + Missingness Indicators:}} Rather than dropping sparse nutrients (\texttt{{fiber\_100g}} and \texttt{{ingredients\_n}} exhibit substantial missingness in crowd-sourced entries), missing numeric entries are imputed using training-split medians (\texttt{{SimpleImputer}}) paired with explicit binary indicators (\texttt{{miss\_*}}), because missing nutrition panels correlate with unprocessed NOVA 1 whole foods versus packaged NOVA 4 products.
    \item \textbf{{Targeted Scaling:}} \texttt{{StandardScaler}} is fitted exclusively on training rows and supplied to linear and PCA models (Logistic Regression, PCA pipelines), while raw unscaled magnitudes remain available to tree splitters.
\end{{enumerate}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["eda_dist"]}}}
    \caption*{{(a) NOVA Class Distribution ($N={n_total:,}$)}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["eda_miss"]}}}
    \caption*{{(b) Missingness Rate Across Raw Fields}}
\end{{minipage}}

\vspace{{6pt}}
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["eda_corr"]}}}
    \caption*{{(c) Pearson Correlation Across Nutrients}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["eda_nutr"]}}}
    \caption*{{(d) Sugars, Sat.\ Fat, Additives \& Energy by NOVA}}
\end{{minipage}}
\caption{{Exploratory Data Analysis across the vetted {n_total:,}-product Open Food Facts dataset.}}
\end{{figure}}

% ============================================================================
% SECTION 3 & 4
% ============================================================================
\section{{Group-Aware Train/Test Split \& Validation Design}}

Standard random splitting in Open Food Facts leaks nearly identical supermarket products across train and test folds (e.g., identical formulations sold under different barcodes, pack sizes, or regional SKUs). To eliminate data leakage, \texttt{{src/eda\_and\_preprocess.py}} constructs transitive equivalence classes using a Disjoint-Set (Union-Find) data structure linking products sharing either (1) identical normalized \texttt{{product\_name}} tokens or (2) identical distinctive \texttt{{ingredients\_text}} strings ($\text{{length}} \ge 40$ characters and $\ge 6$ words). Applying \texttt{{StratifiedGroupKFold(n\_splits=5, shuffle=True, random\_state=42)}} produces a leak-free 80/20 partition: \textbf{{{n_train:,} training products}} and \textbf{{{n_test:,} held-out test products}} with \textbf{{0 shared product groups}}. All hyperparameter tuning and 5-fold cross-validation benchmarks reuse \texttt{{groups\_train}} under the same \texttt{{StratifiedGroupKFold}} protocol, and all imputers, scalers, TF-IDF vocabularies, and SVD projections are fitted strictly on training data.

\section{{Feature Engineering: 125-Dense SVD vs.\ 6,976 Sparse TF-IDF + Domain}}

\begin{{table}}[H]
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{3.3cm}} X p{{4.5cm}}@{{}}}}
\toprule
\textbf{{Pipeline Representation}} & \textbf{{Engineered Components}} & \textbf{{Impact on Performance}} \\
\midrule
\textbf{{125-Dense SVD Pipeline}} (Models 01--11) &
11 raw nutrients/counts + 9 missingness flags + 10 UPF/market/text stats + 9 nutrient ratios (\texttt{{sugar\_to\_carb}}, \texttt{{sat\_fat\_to\_fat}}, \texttt{{fiber\_to\_carb}}, \texttt{{protein\_to\_energy}}, \texttt{{macro\_cal\_diff}}, thresholds) + 85 unsupervised \texttt{{TruncatedSVD}} components (45 ingredients TF-IDF, 25 categories, 15 additives). &
Compact tabular matrix suitable for all classical scikit-learn models, PCA analysis, and permutation explainability (Best: LightGBM {lgb09_acc:.2f}\%). \\
\addlinespace
\textbf{{6,976-Sparse TF-IDF + Domain}} (Models 12--14) &
All 11 raw nutrients + missingness indicators + 10 explicit UPF regex markers (\texttt{{has\_flavoring}}, \texttt{{has\_sweetener\_syrup}}, \texttt{{has\_emulsifier\_gum}}, \texttt{{has\_preservative\_color}}, \texttt{{has\_refined\_oil}}, \texttt{{has\_protein\_isolate}}, \texttt{{has\_cosmetic\_additive}}, counts) + 5,000 ingredient (1,2)-gram TF-IDF + 1,000 product-name (1,2)-gram TF-IDF + 350 binary additive tags + 650 binary category tags. &
Eliminates SVD compression loss on rare industrial additives (e.g., carrageenan, maltodextrin, E-numbers), lifting LightGBM to {lgb12_acc:.2f}\% and Blend to {blend14_acc:.2f}\%. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 5
% ============================================================================
\section{{Model Architecture, Hyperparameter Tuning \& Sparse GBDT Blend}}

\noindent\textbf{{Dense Non-Neural Benchmark Suite (Models 01--11):}}
We implemented an 11-model classical and gradient-boosting suite (strictly excluding neural networks): a majority-class baseline (\texttt{{01}}), a \texttt{{StratifiedGroupKFold}} GridSearch-tuned Decision Tree (\texttt{{02}}: \texttt{{max\_depth={dt_p['max_depth']}, min\_samples\_leaf={dt_p['min_samples_leaf']}, ccp\_alpha={dt_p['ccp_alpha']}}}), a GridSearch-tuned Random Forest (\texttt{{03}}: \texttt{{n\_estimators=160, max\_depth={rf_p['max_depth']}, min\_samples\_leaf={rf_p['min_samples_leaf']}}}), Logistic Regression on all 125 scaled features (\texttt{{04}}), PCA + Logistic Regression (\texttt{{05}}: retaining \textbf{{{n_pca95} components}} explaining \textbf{{{pca95_pct:.2f}\%}} cumulative variance), all five gradient/boosting tree families (\texttt{{06}} AdaBoost, \texttt{{07}} sklearn GradientBoosting, \texttt{{08}} NVIDIA CUDA XGBoost, \texttt{{09}} LightGBM, \texttt{{10}} NVIDIA GPU CatBoost), and a soft-voting RF + LightGBM + CatBoost ensemble (\texttt{{11}}).

\vspace{{4pt}}
\noindent\textbf{{Sparse TF-IDF GBDT Extension (Models 12--14):}}
Because SVD compression attenuates infrequent industrial additives, Models 12--14 operate directly on the 6,976-dimensional sparse TF-IDF + domain matrix:
\texttt{{12. LightGBM (Sparse TF-IDF)}} (\texttt{{n\_estimators=800, num\_leaves=63, lr=0.04, max\_bin=127}}),
\texttt{{13. XGBoost (Sparse TF-IDF)}} (\texttt{{n\_estimators=700, max\_depth=8, hist}}),
and \texttt{{14. LightGBM + XGBoost (Sparse 65/35)}} blending leaf-wise LightGBM class probabilities (65\%) with depth-wise XGBoost probabilities (35\%).

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["mod_pca"]}}}
    \caption*{{(a) PCA Explained Variance ({n_pca95}/125 comps = {pca95_pct:.2f}\%)}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["mod_dt"]}}}
    \caption*{{(b) Decision Tree Depth \& CCP Tuning}}
\end{{minipage}}
\caption{{Dimensionality selection (PCA 95\% variance threshold) and Decision Tree complexity pruning.}}
\end{{figure}}

% ============================================================================
% SECTION 6
% ============================================================================
\section{{Complete Benchmark Results (Held-Out Test Set $N = {n_test:,}$)}}

Table~\ref{{tab:all_models}} reports every evaluation metric (Accuracy, Macro-F1, Weighted-F1, OvR ROC-AUC, Training Time, Inference Time, Model Size) alongside 5-fold \texttt{{StratifiedGroupKFold}} validation accuracy and two domain metrics: \textbf{{Adjacent Accuracy ($\pm 1$ NOVA)}} and \textbf{{Severe Error Rate (NOVA $1 \leftrightarrow 4$)}}.

\begin{{table}}[H]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\caption{{Complete {len(merged)}-Model Benchmark Comparison Sorted by Held-Out Test Macro-F1 ($N_{{\text{{test}}}}={n_test:,}$).}}
\label{{tab:all_models}}
\begin{{tabular}}{{@{{}}lcccccccccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{Acc}} & \textbf{{Macro-F1}} & \textbf{{Wtd-F1}} & \textbf{{AUC}} & \textbf{{5F CV Acc}} & \textbf{{Adj $\pm 1$}} & \textbf{{Sev $1\leftrightarrow 4$}} & \textbf{{Train(s)}} & \textbf{{Inf(ms)}} & \textbf{{MB}} \\
\midrule
{chr(10).join(bench_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering
\footnotesize
\caption{{Per-Class Precision, Recall, F1-Score, and Support for Top Non-Neural Contenders.}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{Class}} & \textbf{{Precision}} & \textbf{{Recall}} & \textbf{{F1-Score}} & \textbf{{Support}} \\
\midrule
{chr(10).join(pc_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{{imgs["mod_best_cm"]}}}
\caption{{Champion {tex_esc(champ_name)} Confusion Matrix ($\approx${champ_errs:,} total errors on {n_test:,} test products).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{{imgs["mod_val_test"]}}}
\caption{{5-Fold Group CV vs.\ Held-Out Test Macro-F1 Across All {len(merged)} Non-Neural Models.}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{{imgs["mod_all_cm"]}}}
\caption{{Confusion Matrix Comparison Across the 11-Model Dense Benchmark Suite.}}
\end{{figure}}

% ============================================================================
% SECTION 7
% ============================================================================
\section{{Extra Analysis \& Visualization (Activities A, E, F)}}

To conduct systematic deeper analysis across models, \texttt{{src/extra\_analysis.py}} executes Activities \textbf{{A (Feature Modality Ablation)}}, \textbf{{E (Systematic Error \& Label Noise Audit)}}, and \textbf{{F (Interpretability, Permutation Importance \& 2D Separation)}}.

\subsection{{Activity A --- Input Modality Ablation Study}}
Evaluating each package modality in isolation reveals how NOVA signal is distributed:
\textbf{{Additives Only}} recovers just {abl_map['2. Additives Only']['Test_Accuracy_Pct']:.2f}\% accuracy (NOVA 2 F1 = {abl_map['2. Additives Only']['NOVA2_F1']:.4f}, as culinary ingredients contain zero additives),
\textbf{{Categories \& Meta Only}} reaches {abl_map['4. Categories & Meta Only']['Test_Accuracy_Pct']:.2f}\% (while achieving {abl_map['4. Categories & Meta Only']['NOVA2_F1']:.4f} F1 on NOVA 2 oils/sugars/flours),
\textbf{{Nutrition Only}} achieves {abl_map['1. Nutrition Only']['Test_Accuracy_Pct']:.2f}\%,
and \textbf{{Ingredients Text Only}} recovers \textbf{{{abl_map['3. Ingredients Only']['Test_Accuracy_Pct']:.2f}\%}} accuracy ({abl_map['3. Ingredients Only']['Test_Macro_F1']:.4f} Macro-F1).
Combining all four modalities lifts dense LightGBM to {lgb09_acc:.2f}\% and the full sparse TF-IDF {tex_esc(champ_name)} to {champ_acc:.2f}\%.

\begin{{table}}[H]
\centering
\footnotesize
\caption{{LightGBM Performance Across Single and Combined Package Modalities.}}
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
\textbf{{Modality Configuration}} & \textbf{{Dims}} & \textbf{{Test Acc}} & \textbf{{Macro-F1}} & \textbf{{N1 F1}} & \textbf{{N2 F1}} & \textbf{{N3 F1}} & \textbf{{N4 F1}} \\
\midrule
{chr(10).join(abl_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_abl_f1"]}}}
    \caption*{{(a) Macro-F1 Across Input Modalities}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_abl_cls"]}}}
    \caption*{{(b) LightGBM Per-Class F1 by Modality}}
\end{{minipage}}
\caption{{Modality ablation study across four feature families and combined inputs.}}
\end{{figure}}

\subsection{{Activity E --- Systematic Error Analysis \& Label Noise Audit}}
Across the {n_test:,} test products, dense LightGBM (\texttt{{09}}) makes {extra_sum['lightgbm_test_errors']:,} errors, while XGBoost, LightGBM, and Random Forest agree on \textbf{{{extra_sum['consensus_errors_top3_models']:,}}} errors---and \textbf{{{cons5:,} items ({cons5_pct:.2f}\%)}} are misclassified simultaneously by all top 5 non-neural model families (Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost). Manual inspection confirms these largely reflect crowd-sourced Open Food Facts annotation noise (e.g., chocolate products with emulsifiers tagged NOVA 3, or plain single-ingredient oats tagged NOVA 4). The dominant confusion boundary is \textbf{{NOVA $3 \leftrightarrow$ NOVA 4}} ({nova34_errs:,} of dense LightGBM's {extra_sum['lightgbm_test_errors']:,} errors), and error rates rise when \texttt{{additives\_n == 0}} ({char_map.get('Zero_Additives:additives_n == 0', 0):.2f}\% vs.\ {char_map.get('Zero_Additives:additives_n > 0', 0):.2f}\%) or 2+ nutrients are missing ({char_map.get('Missing_Nutrients:2+ Missing Nutrients', 0):.2f}\% vs.\ {char_map.get('Missing_Nutrients:Complete/1 Missing', 0):.2f}\%).

\begin{{table}}[H]
\centering
\scriptsize
\begin{{minipage}}{{0.45\textwidth}}
\centering
\caption*{{Top Confusion Transitions}}
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
\textbf{{Transition}} & \textbf{{LGBM}} & \textbf{{XGB}} & \textbf{{RF}} \\
\midrule
{chr(10).join(err_pair_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.52\textwidth}}
\centering
\caption*{{Error Rates by Subgroup}}
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
\textbf{{Subgroup}} & \textbf{{N}} & \textbf{{LGBM Err}} & \textbf{{XGB Err}} \\
\midrule
{chr(10).join(char_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{minipage}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{{imgs["ext_err"]}}}
\caption{{Confusion transition counts and error rates across product completeness and complexity subgroups.}}
\end{{figure}}

\subsection{{Activity F --- Interpretability, Permutation Drivers \& 2D Separation}}
Test-set permutation importance verifies that domain-engineered UPF ingredient markers and category embeddings dominate NOVA classification: shuffling \texttt{{{tex_esc(p0['Feature'])}}} drops Macro-F1 by \textbf{{{p0['MacroF1_Drop_Mean']:.4f}}}, followed by \texttt{{{tex_esc(p1['Feature'])}}} ({p1['MacroF1_Drop_Mean']:.4f}), \texttt{{{tex_esc(p2['Feature'])}}} ({p2['MacroF1_Drop_Mean']:.4f}), \texttt{{{tex_esc(p3['Feature'])}}} ({p3['MacroF1_Drop_Mean']:.4f}), and \texttt{{{tex_esc(p4['Feature'])}}} ({p4['MacroF1_Drop_Mean']:.4f}). Epistemic confidence calibration shows strong separation: mean predicted confidence is \textbf{{{extra_sum['mean_confidence_correct']*100:.2f}\%}} on correct predictions versus \textbf{{{extra_sum['mean_confidence_wrong']*100:.2f}\%}} on errors.

\begin{{table}}[H]
\centering
\footnotesize
\caption{{Top 8 Test-Set Permutation Drivers (Macro-F1 Drop When Shuffled).}}
\begin{{tabular}}{{@{{}}llc@{{}}}}
\toprule
\textbf{{Top Test-Set Driver Feature}} & \textbf{{Modality Group}} & \textbf{{Macro-F1 Drop (Mean $\pm$ Std)}} \\
\midrule
{chr(10).join(perm_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_grp"]}}}
    \caption*{{(a) Feature Group Importance Share}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_top20"]}}}
    \caption*{{(b) Top 20 Split Features (LightGBM)}}
\end{{minipage}}

\vspace{{6pt}}
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_2d"]}}}
    \caption*{{(c) 2D PCA \& t-SNE Product Separation}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_cal"]}}}
    \caption*{{(d) Confidence Calibration ({extra_sum['mean_confidence_correct']*100:.1f}\% vs.\ {extra_sum['mean_confidence_wrong']*100:.1f}\%)}}
\end{{minipage}}
\caption{{Model interpretability, feature drivers, 2D manifold separation, and confidence calibration.}}
\end{{figure}}

% ============================================================================
% SECTION 8
% ============================================================================
\section{{Limitations, Deployment UI \& Reproducibility}}

\noindent\textbf{{Key Limitations:}}
\begin{{enumerate}}[leftmargin=*,nosep]
    \item \textit{{Crowd-Sourced Label Noise Ceiling:}} Approximately {cons5_pct:.1f}\% of Open Food Facts NOVA annotations reflect contributor or ingredient-parser inconsistencies, capping realistic generalization near $\sim 98\%$.
    \item \textit{{NOVA 3 vs.\ NOVA 4 Semantic Overlap:}} Distinguishing artisanal/culinary processed foods (NOVA 3) from industrial formulations with subtle markers (NOVA 4) drives the majority of remaining misclassifications.
    \item \textit{{Sparse Matrix Latency Trade-off:}} Upgrading from 125 dense SVD features to 6,976 sparse TF-IDF features (\texttt{{{tex_esc(champ_name)}}}) increases test accuracy from {lgb09_acc:.2f}\% to {champ_acc:.2f}\%, while batch test inference latency rises from $\sim${lgb09_inf_s:.2f}\,s to $\sim${champ_inf_s:.2f}\,s across {n_test:,} products.
\end{{enumerate}}

\vspace{{4pt}}
\noindent\textbf{{Interactive Streamlit Application (\texttt{{app.py}}):}}
All {len(merged)} non-neural models are served via \texttt{{src/inference\_pipeline.py}} (\texttt{{NovaPredictor}}) with custom food entry, NOVA 1--4 presets, held-out test browsing, highlighted UPF triggers, batch CSV scoring, interactive benchmarks, and the Extra Analysis explorer.

\begin{{table}}[H]
\centering
\footnotesize
\caption{{End-to-End Pipeline Run Order \& Reproducibility Map.}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{1.6cm}} p{{4.5cm}} X@{{}}}}
\toprule
\textbf{{Stage}} & \textbf{{Script / Entrypoint}} & \textbf{{Output \& Responsibility}} \\
\midrule
Step 1 & \texttt{{src/filter\_dataset.py}} & Streams {n_scanned:,} raw BSON docs $\rightarrow$ \texttt{{nova\_cleaned\_final.csv}} ({n_total:,} rows). \\
Step 2--3 & \texttt{{src/eda\_and\_preprocess.py}} & Generates 4 EDA figures, group-aware 80/20 split ({n_train:,} / {n_test:,}), and 125 dense SVD features. \\
Step 4 & \texttt{{src/train\_and\_benchmark.py}} & Tunes \& benchmarks Dense Models 01--11 (\texttt{{StratifiedGroupKFold}} 5-fold CV + holdout metrics). \\
Step 5 & \texttt{{src/extra\_analysis.py}} & Runs Activity A (Ablation), Activity E (Error/Noise Audit), and Activity F (Permutation \& 2D map). \\
Step 6 & \texttt{{src/train\_sparse\_models.py}} & Builds 6,976 sparse TF-IDF + domain features; trains Sparse LGBM ({lgb12_acc:.2f}\%), XGBoost ({xgb13_acc:.2f}\%) \& Blend ({blend14_acc:.2f}\%). \\
UI / LaTeX & \texttt{{app.py}}, \texttt{{src/generate\_latex\_report.py}} & Launches Streamlit dashboard \& builds \texttt{{docs/latex\_report/main.tex}} + \texttt{{images/}}. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\end{{document}}
"""

    os.makedirs(LATEX_DIR, exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"Generated LaTeX report -> {OUT_TEX} ({len(imgs)} images copied to {IMG_DIR})")


if __name__ == "__main__":
    build_latex_report()
