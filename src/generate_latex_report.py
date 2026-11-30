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
        f"{tex_esc(r['Segment'])} & {int(r['Count']):,} & {r['LightGBM_Error_Pct']:.2f}\\% & {r['XGBoost_Error_Pct']:.2f}\\% \\\\"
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
\lfoot{{\small\color{{slate}} Group-Aware 80/20 Split ($N_{{\text{{train}}}}={n_train:,}$, $N_{{\text{{test}}}}={n_test:,}$)}}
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
\footnotesize Products ({len(merged)} Non-Neural Models) \\
\hline
\end{{tabularx}}
\end{{center}}

\vspace{{4pt}}
\noindent\textbf{{Executive Summary:}}
We classify packaged foods into four NOVA groups: unprocessed or minimally processed foods (1), culinary ingredients (2), processed foods (3), and ultra-processed foods (4). We evaluated {len(merged)} non-neural models on a group-aware split with {n_train:,} training and {n_test:,} test products. \textbf{{{tex_esc(champ_name)}}} achieves \textbf{{{champ_acc:.2f}\% test accuracy}} ({champ_errs:,} errors) and \textbf{{{champ_f1:.4f} macro-F1}}. Its adjacent accuracy is {champ_adj:.2f}\%, and its severe error rate is {champ_sev:.2f}\%.

% ============================================================================
% SECTION 1
% ============================================================================
\section{{Dataset Source, Provenance \& Target Definition}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Source, Licence \& Citation:}} Public \textbf{{Open Food Facts}} MongoDB BSON archive (94.74\,GB, downloaded \textbf{{22 Nov 2026}}) under \textbf{{ODbL v1.0}}.\\
    \textit{{Citation: Open Food Facts contributors (2026). Open Food Facts food products database. Retrieved November 22, 2026, from \url{{https://world.openfoodfacts.org}} (ODbL 1.0).}}
    \item \textbf{{Inputs \& Label Quality:}} The database pairs nutrition, ingredients, additives, and categories with recorded NOVA labels. Missing additive counts are stored as zero, so a recorded zero can reflect either an absent count or a reported count of zero.
\end{{itemize}}

% ============================================================================
% SECTION 2
% ============================================================================
\section{{Exploratory Data Analysis, Cleaning \& Preprocessing}}
The filter streamed {n_scanned:,} BSON records using \path{{src/filter_dataset.py}}. Each product needed a valid NOVA group, a name, and at least three recorded core nutrients. The filter removed duplicate barcodes and enforced plausibility limits (up to 1,000 kcal, 100 g for each macronutrient, 40 g sodium, 100 additives, and 500 ingredients). Sugars could exceed total carbohydrates by at most 0.5 g, and saturated fat could exceed total fat by at most 0.5 g. The final dataset contains \textbf{{{n_total:,} products}}: NOVA 1 has {n_counts.get(1,0):,}, NOVA 2 has {n_counts.get(2,0):,}, NOVA 3 has {n_counts.get(3,0):,}, and NOVA 4 has {n_counts.get(4,0):,}.

\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{No Target Proxy:}} Excluded \texttt{{nutriscore\_grade}} (a downstream composite score) from all features.
    \item \textbf{{Train-Split Median Imputation + Missingness Flags:}} Imputed sparse fields (e.g., \texttt{{fiber\_100g}}, \texttt{{ingredients\_n}}) using training medians paired with binary \texttt{{miss\_*}} indicators because missing nutrition panels correlate with NOVA 1 whole foods.
    \item \textbf{{Targeted Scaling:}} \texttt{{StandardScaler}} (train-fit only) feeds linear/PCA models; trees use raw scales.
\end{{itemize}}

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

\vspace{{4pt}}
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
\caption{{Exploratory Data Analysis across the {n_total:,}-product Open Food Facts dataset.}}
\end{{figure}}

% ============================================================================
% SECTION 3 & 4
% ============================================================================
\section{{Group-Aware Train/Test Split \& Validation Design}}
\path{{src/eda_and_preprocess.py}} uses Union-Find to group items sharing a normalized name or a distinctive ingredient string ($\ge 40$ characters, $\ge 6$ words). A stratified group split yields \textbf{{{n_train:,} train}} and \textbf{{{n_test:,} test}} rows with \textbf{{0 shared product groups}}. Near-duplicates with different normalized text can still cross the split.

Decision Tree and Random Forest tuning uses three group folds. The dense benchmark uses five group folds after fitting preprocessing on the full training partition, so dense validation folds can influence the preprocessing. The sparse benchmark fits preprocessing within each of its five training folds. Both final preprocessors are fitted on the training partition before scoring the held-out set.

\section{{Feature Engineering: 125-Dense SVD vs.\ 6,976 Sparse TF-IDF + Domain}}
\begin{{table}}[H]
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\raggedright\arraybackslash}}p{{3.4cm}} >{{\raggedright\arraybackslash}}X >{{\raggedright\arraybackslash}}p{{4.4cm}}@{{}}}}
\toprule
\textbf{{Pipeline}} & \textbf{{Engineered Components}} & \textbf{{Impact}} \\
\midrule
\textbf{{125-Dense SVD}} (Models 01--11) &
11 raw nutrients and counts, 9 missingness flags, 20 derived features, and 85 \texttt{{TruncatedSVD}} components (45 ingredients, 25 categories, 15 additives). &
Compact tabular input for all classical models, PCA, and permutation analysis (LightGBM: {lgb09_acc:.2f}\%). \\
\addlinespace
\textbf{{6,976-Sparse TF-IDF}} (Models 12--14) &
11 raw nutrients and counts, missingness flags, 10 domain features, and sparse text features capped at 5,000 ingredient terms, 1,000 product-name terms, 350 additive tags, and 650 category tags. &
Retains individual text features. Test accuracy reached {lgb12_acc:.2f}\% for LightGBM and {blend14_acc:.2f}\% for the blend. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 5
% ============================================================================
\section{{Model Setup, Tuning \& Sparse Blend}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Dense Non-Neural Suite (01--11):}} Majority baseline (01), tuned Decision Tree (02, depth {dt_p['max_depth']}, minimum leaf size {dt_p['min_samples_leaf']}, pruning penalty {dt_p['ccp_alpha']}), and tuned Random Forest (03, 160 trees, depth {rf_p['max_depth']}, minimum leaf size {rf_p['min_samples_leaf']}). Logistic Regression uses all 125 scaled features (04) or {n_pca95} PCA components retaining {pca95_pct:.2f}\% of variance (05). Models 06--10 are AdaBoost, scikit-learn Gradient Boosting, XGBoost, LightGBM, and CatBoost. Model 11 combines Random Forest, LightGBM, and CatBoost by soft voting.
    \item \textbf{{Sparse TF-IDF Extension (12--14):}} LightGBM (12) uses 800 trees, 63 leaves, and a 0.04 learning rate. XGBoost (13) uses 700 depth-8 trees and histogram splits. The blend (14) weights their probabilities 65/35.
\end{{itemize}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["mod_pca"]}}}
    \caption*{{(a) PCA Explained Variance ({n_pca95}/125 comps = {pca95_pct:.2f}\%)}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth,trim=23bp 0 0 0,clip]{{{imgs["mod_dt"]}}}
    \caption*{{(b) Decision Tree Tuning (3-Fold CV Macro-F1)}}
\end{{minipage}}
\caption{{Dimensionality selection (PCA 95\% variance threshold) and Decision Tree complexity pruning.}}
\end{{figure}}

% ============================================================================
% SECTION 6
% ============================================================================
\section{{Complete Benchmark Results (Held-Out Test Set $N = {n_test:,}$)}}
Table~\ref{{tab:all_models}} reports test accuracy, macro- and weighted F1, ROC-AUC, five-fold group validation accuracy, training and inference times, and model size. Adjacent accuracy counts predictions within one NOVA group of the recorded label. Severe errors interchange NOVA 1 and 4.

\begin{{table}}[H]
\centering
\caption{{Complete {len(merged)}-Model Benchmark Sorted by Test Macro-F1 ($N_{{\text{{test}}}}={n_test:,}$).}}
\label{{tab:all_models}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lcccccccccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{Acc}} & \textbf{{Macro-F1}} & \textbf{{Wtd-F1}} & \textbf{{AUC}} & \textbf{{5F CV Acc}} & \textbf{{Adj $\pm 1$}} & \textbf{{Sev $1\leftrightarrow 4$}} & \textbf{{Train(s)}} & \textbf{{Inf(ms)}} & \textbf{{MB}} \\
\midrule
{chr(10).join(bench_rows_tex)}
\bottomrule
\end{{tabular}}%
}}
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
\includegraphics[width=0.90\textwidth]{{{imgs["mod_best_cm"]}}}
\caption{{Champion {tex_esc(champ_name)} Confusion Matrix ($\approx${champ_errs:,} errors on {n_test:,} test products).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.94\textwidth]{{{imgs["mod_val_test"]}}}
\caption{{5-Fold Group CV vs.\ Held-Out Test Macro-F1 Across All {len(merged)} Non-Neural Models.}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{{imgs["mod_all_cm"]}}}
\caption{{Confusion Matrix Comparison Across the 11-Model Dense Benchmark Suite.}}
\end{{figure}}

% ============================================================================
% SECTION 7
% ============================================================================
\section{{Extra Analysis \& Visualization (Activities A, E, F)}}

\subsection{{Activity A --- Input Modality Ablation Study}}
\textbf{{Additives Only}} achieves {abl_map['2. Additives Only']['Test_Accuracy_Pct']:.2f}\% (NOVA 2 F1 = {abl_map['2. Additives Only']['NOVA2_F1']:.4f}), \textbf{{Categories \& Meta Only}} {abl_map['4. Categories & Meta Only']['Test_Accuracy_Pct']:.2f}\% ({abl_map['4. Categories & Meta Only']['NOVA2_F1']:.4f} F1 on NOVA 2), \textbf{{Nutrition Only}} {abl_map['1. Nutrition Only']['Test_Accuracy_Pct']:.2f}\%, and \textbf{{Ingredients Only}} \textbf{{{abl_map['3. Ingredients Only']['Test_Accuracy_Pct']:.2f}\%}}. Combining all 4 modalities yields {lgb09_acc:.2f}\% (dense) and {champ_acc:.2f}\% (sparse).

\begin{{table}}[H]
\centering
\footnotesize
\caption{{LightGBM Performance Across Single and Combined Package Modalities.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
\textbf{{Modality Configuration}} & \textbf{{Dims}} & \textbf{{Test Acc}} & \textbf{{Macro-F1}} & \textbf{{N1 F1}} & \textbf{{N2 F1}} & \textbf{{N3 F1}} & \textbf{{N4 F1}} \\
\midrule
{chr(10).join(abl_rows_tex)}
\bottomrule
\end{{tabular}}%
}}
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
Dense LightGBM disagrees with the recorded label on {extra_sum['lightgbm_test_errors']:,} test products. XGBoost, LightGBM, and Random Forest share \textbf{{{extra_sum['consensus_errors_top3_models']:,}}} errors. Five classifiers share errors on \textbf{{{cons5:,} products ({cons5_pct:.2f}\%)}}. These disagreements identify examples for manual review. The most frequent confusion is between \textbf{{NOVA 3 and 4}} ({nova34_errs:,} of {extra_sum['lightgbm_test_errors']:,} dense LightGBM errors). Dense LightGBM's error rate is higher when the recorded additive count is zero ({char_map.get('Zero_Additives:additives_n == 0', 0):.2f}\% vs.\ {char_map.get('Zero_Additives:additives_n > 0', 0):.2f}\%) or at least two nutrients are missing ({char_map.get('Missing_Nutrients:2+ Missing Nutrients', 0):.2f}\% vs.\ {char_map.get('Missing_Nutrients:Complete/1 Missing', 0):.2f}\%).

\begin{{table}}[H]
\centering
\begin{{minipage}}[t]{{0.42\textwidth}}
\centering
\caption*{{Top Confusion Transitions}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
\textbf{{Transition}} & \textbf{{LGBM}} & \textbf{{XGB}} & \textbf{{RF}} \\
\midrule
{chr(10).join(err_pair_rows_tex)}
\bottomrule
\end{{tabular}}%
}}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.55\textwidth}}
\centering
\caption*{{Error Rates by Subgroup}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
\textbf{{Subgroup}} & \textbf{{N}} & \textbf{{LGBM Err}} & \textbf{{XGB Err}} \\
\midrule
{chr(10).join(char_rows_tex)}
\bottomrule
\end{{tabular}}%
}}
\end{{minipage}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\textwidth]{{{imgs["ext_err"]}}}
\caption{{Confusion transition counts and error rates across product completeness and complexity subgroups.}}
\end{{figure}}

\subsection{{Activity F --- Interpretability, Permutation Drivers \& 2D Separation}}
For dense LightGBM, shuffling \path{{{p0['Feature']}}} reduces test macro-F1 by \textbf{{{p0['MacroF1_Drop_Mean']:.4f}}}. The next largest reductions are for \path{{{p1['Feature']}}} ({p1['MacroF1_Drop_Mean']:.4f}) and \path{{{p2['Feature']}}} ({p2['MacroF1_Drop_Mean']:.4f}). Mean predicted confidence is \textbf{{{extra_sum['mean_confidence_correct']*100:.2f}\%}} on correct predictions and \textbf{{{extra_sum['mean_confidence_wrong']*100:.2f}\%}} on errors.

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

\vspace{{4pt}}
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_2d"]}}}
    \caption*{{(c) 2D PCA \& t-SNE Product Separation}}
\end{{minipage}}\hfill
\begin{{minipage}}{{0.48\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{imgs["ext_cal"]}}}
    \caption*{{(d) Confidence by Prediction Outcome}}
\end{{minipage}}
\caption{{Feature importance, 2D projections, and confidence distributions for correct and incorrect predictions.}}
\end{{figure}}

% ============================================================================
% SECTION 8
% ============================================================================
\section{{Limitations, Deployment UI \& Reproducibility}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Limitations:}} Estimating the source-label error rate or an accuracy ceiling requires independent labels. In the recorded benchmark, sparse LightGBM improved on dense LightGBM by {champ_acc - lgb09_acc:.2f} percentage points of accuracy. Batch inference on {n_test:,} rows took {champ_inf_s:.2f}\,s for sparse LightGBM and {lgb09_inf_s:.2f}\,s for dense LightGBM.
    \item \textbf{{Interactive UI (\texttt{{app.py}}):}} Offers {len(merged) - 1} selectable predictors through \path{{src/inference_pipeline.py}} for live single-product and batch predictions. The dashboard displays the saved benchmarks and extra analysis.
    \item \textbf{{Hardware:}} The app and current training commands run on CPU. The tables retain the original CUDA/GPU model names for traceability. Retraining can change scores and timings.
\end{{itemize}}

\begin{{table}}[H]
\centering
\footnotesize
\caption{{End-to-End Pipeline Run Order \& Reproducibility Map.}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}l >{{\raggedright\arraybackslash}}p{{4.5cm}} >{{\raggedright\arraybackslash}}X@{{}}}}
\toprule
\textbf{{Stage}} & \textbf{{Script / Entrypoint}} & \textbf{{Output \& Responsibility}} \\
\midrule
Step 1 & \path{{src/filter_dataset.py}} & Filters {n_scanned:,} BSON records into a cleaned CSV ({n_total:,} rows). \\
Step 2--3 & \path{{src/eda_and_preprocess.py}} & EDA plots, group-aware split ({n_train:,}/{n_test:,}), and 125 dense features. \\
Step 4 & \path{{src/train_and_benchmark.py}} & Tunes and benchmarks dense models 01--11. \\
Step 5 & \path{{src/extra_analysis.py}} & Runs Activities A (Ablation), E (Error Audit), and F (Explainability). \\
Step 6 & \path{{src/train_sparse_models.py}} & Trains and evaluates sparse LightGBM and XGBoost and evaluates their blend. \\
UI / LaTeX & \path{{app.py}}, \path{{src/generate_latex_report.py}} & Launches the app or regenerates the report source and images. \\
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
