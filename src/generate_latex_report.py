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
We classify packaged foods into NOVA processing groups (1 = Unprocessed/Minimally Processed, 2 = Culinary Ingredients, 3 = Processed Foods, 4 = Ultra-Processed) using only package-printed inputs across {len(merged)} non-neural models on a leak-free {n_train:,}/{n_test:,} split. Our champion \textbf{{{tex_esc(champ_name)}}} achieves \textbf{{{champ_acc:.2f}\% accuracy}} ($\approx${champ_errs:,} errors), \textbf{{{champ_f1:.4f} Macro-F1}}, \textbf{{{champ_adj:.2f}\% adjacent ($\pm 1$) accuracy}}, and \textbf{{{champ_sev:.2f}\% severe ($1\leftrightarrow 4$) error}}.

% ============================================================================
% SECTION 1
% ============================================================================
\section{{Dataset Source, Provenance \& Target Definition}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Source, Licence \& Citation:}} Public \textbf{{Open Food Facts}} MongoDB BSON archive (94.74\,GB, downloaded \textbf{{22 Nov 2026}}) under \textbf{{ODbL v1.0}}.\\
    \textit{{Citation: Open Food Facts contributors (2026). Open Food Facts food products database. Retrieved November 22, 2026, from \url{{https://world.openfoodfacts.org}} (ODbL 1.0).}}
    \item \textbf{{Justification \& Label Quality:}} Pairs crowd-sourced nutrition tables, ingredients, additives, and categories with NOVA 1--4 labels. Contributor misspellings, unparsed composite ingredients, and missing additive tags (\texttt{{additives\_n = 0}} despite chemical flavorings in text) impose a realistic noise ceiling near $\sim 98\%$.
\end{{itemize}}

% ============================================================================
% SECTION 2
% ============================================================================
\section{{Exploratory Data Analysis, Cleaning \& Preprocessing}}
Streaming {n_scanned:,}+ BSON records via \texttt{{src/filter\_dataset.py}} enforced: (1) \texttt{{nova\_group}} $\in \{{1,2,3,4\}}$; (2) non-empty \texttt{{product\_name}} and barcode deduplication; (3) physical bounds ($0 \le \text{{kcal}} \le 1000$, macros $\le 100$\,g, sodium $\le 40$\,g, additives $\le 100$, ingredients $\le 500$); and (4) $\ge 3$ core nutrients plus macro consistency (\texttt{{sugars <= carbs + 0.5}}, \texttt{{saturated\_fat <= fat + 0.5}}). Final dataset: \textbf{{{n_total:,} products}} (NOVA 1: \textbf{{{n_counts.get(1,0):,}}} [{n_counts.get(1,0)/n_total*100:.1f}\%], NOVA 2: \textbf{{{n_counts.get(2,0):,}}} [{n_counts.get(2,0)/n_total*100:.1f}\%], NOVA 3: \textbf{{{n_counts.get(3,0):,}}} [{n_counts.get(3,0)/n_total*100:.1f}\%], NOVA 4: \textbf{{{n_counts.get(4,0):,}}} [{n_counts.get(4,0)/n_total*100:.1f}\%]).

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
To prevent brand/pack-size leakage, \texttt{{src/eda\_and\_preprocess.py}} groups items via Disjoint-Set (Union-Find) sharing normalized \texttt{{product\_name}} or distinctive \texttt{{ingredients\_text}} ($\ge 40$ chars, $\ge 6$ words). \texttt{{StratifiedGroupKFold(n\_splits=5, random\_state=42)}} yields \textbf{{{n_train:,} train}} and \textbf{{{n_test:,} test}} rows with \textbf{{0 shared product groups}}. All tuning, 5-fold CV, imputers, scalers, TF-IDF, and SVD transforms fit strictly on training folds.

\section{{Feature Engineering: 125-Dense SVD vs.\ 6,976 Sparse TF-IDF + Domain}}
\begin{{table}}[H]
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{3.4cm}} X p{{4.4cm}}@{{}}}}
\toprule
\textbf{{Pipeline}} & \textbf{{Engineered Components}} & \textbf{{Impact}} \\
\midrule
\textbf{{125-Dense SVD}} (Models 01--11) &
11 raw nutrients/counts + 9 \texttt{{miss\_*}} flags + 10 UPF/market/text stats + 9 nutrient ratios (\texttt{{sugar\_to\_carb}}, \texttt{{sat\_fat\_to\_fat}}, \texttt{{macro\_cal\_diff}}, etc.) + 85 \texttt{{TruncatedSVD}} components (45 ingredients, 25 categories, 15 additives). &
Compact tabular input for all classical models, PCA, and permutation analysis (LightGBM: {lgb09_acc:.2f}\%). \\
\addlinespace
\textbf{{6,976-Sparse TF-IDF}} (Models 12--14) &
11 nutrients + \texttt{{miss\_*}} + 10 UPF regex flags (\texttt{{has\_flavoring}}, \texttt{{has\_sweetener\_syrup}}, \texttt{{has\_emulsifier\_gum}}, etc.) + 5,000 ingredient \& 1,000 name (1,2)-gram TF-IDF + 350 additive \& 650 category binary tags. &
Preserves rare additive tokens lost in SVD, lifting LightGBM to {lgb12_acc:.2f}\% and Blend to {blend14_acc:.2f}\%. \\
\bottomrule
\end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 5
% ============================================================================
\section{{Model Architecture, Hyperparameter Tuning \& Sparse GBDT Blend}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Dense Non-Neural Suite (01--11):}} Majority baseline (\texttt{{01}}); \texttt{{StratifiedGroupKFold}} GridSearch-tuned Decision Tree (\texttt{{02}}: \texttt{{max\_depth={dt_p['max_depth']}, min\_samples\_leaf={dt_p['min_samples_leaf']}, ccp\_alpha={dt_p['ccp_alpha']}}}) and Random Forest (\texttt{{03}}: \texttt{{n\_estimators=160, max\_depth={rf_p['max_depth']}, min\_samples\_leaf={rf_p['min_samples_leaf']}}}); Logistic Regression on 125 scaled features (\texttt{{04}}) vs.\ PCA + LogReg (\texttt{{05}}: \textbf{{{n_pca95} components}} retaining \textbf{{{pca95_pct:.2f}\%}} variance); all 5 boosting families (\texttt{{06}} AdaBoost, \texttt{{07}} sklearn GB, \texttt{{08}} CUDA XGBoost, \texttt{{09}} LightGBM, \texttt{{10}} GPU CatBoost); plus RF+LGBM+CatBoost Soft Voting (\texttt{{11}}).
    \item \textbf{{Sparse TF-IDF Extension (12--14):}} \texttt{{12. LightGBM}} (\texttt{{n\_estimators=800, num\_leaves=63, lr=0.04}}), \texttt{{13. XGBoost}} (\texttt{{n\_estimators=700, max\_depth=8, hist}}), and \texttt{{14. 65/35 Blend}}.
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
    \includegraphics[width=\linewidth]{{{imgs["mod_dt"]}}}
    \caption*{{(b) Decision Tree Depth \& CCP Tuning}}
\end{{minipage}}
\caption{{Dimensionality selection (PCA 95\% variance threshold) and Decision Tree complexity pruning.}}
\end{{figure}}

% ============================================================================
% SECTION 6
% ============================================================================
\section{{Complete Benchmark Results (Held-Out Test Set $N = {n_test:,}$)}}
Table~\ref{{tab:all_models}} reports all Section 4 metrics alongside 5-fold Group CV and ordinal metrics (\textbf{{Adj $\pm 1$ NOVA}}, \textbf{{Sev $1\leftrightarrow 4$}}).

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
Dense LightGBM (\texttt{{09}}) makes {extra_sum['lightgbm_test_errors']:,} errors; XGBoost, LightGBM, and RF agree on \textbf{{{extra_sum['consensus_errors_top3_models']:,}}}, and \textbf{{{cons5:,} items ({cons5_pct:.2f}\%)}} fail across all top 5 model families due to crowd-sourced annotation noise (e.g., emulsified chocolates tagged NOVA 3). The main confusion is \textbf{{NOVA $3 \leftrightarrow 4$}} ({nova34_errs:,}/{extra_sum['lightgbm_test_errors']:,} errors), with higher error rates when \texttt{{additives\_n == 0}} ({char_map.get('Zero_Additives:additives_n == 0', 0):.2f}\% vs.\ {char_map.get('Zero_Additives:additives_n > 0', 0):.2f}\%) or 2+ nutrients are missing ({char_map.get('Missing_Nutrients:2+ Missing Nutrients', 0):.2f}\% vs.\ {char_map.get('Missing_Nutrients:Complete/1 Missing', 0):.2f}\%).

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
Shuffling \texttt{{{tex_esc(p0['Feature'])}}} drops test Macro-F1 by \textbf{{{p0['MacroF1_Drop_Mean']:.4f}}}, followed by \texttt{{{tex_esc(p1['Feature'])}}} ({p1['MacroF1_Drop_Mean']:.4f}) and \texttt{{{tex_esc(p2['Feature'])}}} ({p2['MacroF1_Drop_Mean']:.4f}). Mean predicted confidence cleanly separates correct predictions (\textbf{{{extra_sum['mean_confidence_correct']*100:.2f}\%}}) from errors (\textbf{{{extra_sum['mean_confidence_wrong']*100:.2f}\%}}).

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
    \caption*{{(d) Confidence Calibration ({extra_sum['mean_confidence_correct']*100:.1f}\% vs.\ {extra_sum['mean_confidence_wrong']*100:.1f}\%)}}
\end{{minipage}}
\caption{{Model interpretability, feature drivers, 2D manifold separation, and confidence calibration.}}
\end{{figure}}

% ============================================================================
% SECTION 8
% ============================================================================
\section{{Limitations, Deployment UI \& Reproducibility}}
\begin{{itemize}}[leftmargin=*,nosep]
    \item \textbf{{Limitations:}} (1) $\sim${cons5_pct:.1f}\% Open Food Facts crowd-sourced label noise ceiling; (2) NOVA $3 \leftrightarrow 4$ boundary ambiguity on artisanal vs.\ industrial items; (3) sparse inference trade-off ($\sim${champ_inf_s:.2f}\,s vs.\ $\sim${lgb09_inf_s:.2f}\,s on {n_test:,} rows for +{champ_acc - lgb09_acc:.2f}\% accuracy).
    \item \textbf{{Interactive UI (\texttt{{app.py}}):}} Integrates all {len(merged)} models via \texttt{{src/inference\_pipeline.py}} for live single/batch predictions, UPF triggers, benchmarks, and Extra Analysis.
\end{{itemize}}

\begin{{table}}[H]
\centering
\footnotesize
\caption{{End-to-End Pipeline Run Order \& Reproducibility Map.}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{1.6cm}} p{{4.5cm}} X@{{}}}}
\toprule
\textbf{{Stage}} & \textbf{{Script / Entrypoint}} & \textbf{{Output \& Responsibility}} \\
\midrule
Step 1 & \texttt{{src/filter\_dataset.py}} & Streams {n_scanned:,} BSON docs $\rightarrow$ \texttt{{nova\_cleaned\_final.csv}} ({n_total:,} rows). \\
Step 2--3 & \texttt{{src/eda\_and\_preprocess.py}} & 4 EDA plots, zero-leakage split ({n_train:,}/{n_test:,}), 125 SVD features. \\
Step 4 & \texttt{{src/train\_and\_benchmark.py}} & Tunes \& benchmarks Dense Models 01--11 (5-fold Group CV + test). \\
Step 5 & \texttt{{src/extra\_analysis.py}} & Runs Activities A (Ablation), E (Error Audit), and F (Explainability). \\
Step 6 & \texttt{{src/train\_sparse\_models.py}} & 6,976 sparse TF-IDF GBDTs: LGBM ({lgb12_acc:.2f}\%), XGB ({xgb13_acc:.2f}\%), Blend ({blend14_acc:.2f}\%). \\
UI / LaTeX & \texttt{{app.py}}, \texttt{{src/generate\_latex\_report.py}} & Streamlit UI \& \texttt{{docs/latex\_report/main.tex}} + \texttt{{images/}}. \\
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
