"""
app.py
------
Interactive Streamlit User Interface for the NOVA Food Processing Classifier.
Integrates directly with the saved 14-model non-neural ML pipeline (models/*.joblib)
and train-fitted preprocessing transformers (models/preprocessors/*.joblib).

Run:
    streamlit run E:/ML/Project/app.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
BENCH_DIR = os.path.join(BASE_DIR, "outputs", "benchmarks")
EXTRA_DIR = os.path.join(BASE_DIR, "outputs", "extra_analysis")
EXTRA_FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures", "extra_analysis")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "figures", "models")
EDA_DIR = os.path.join(BASE_DIR, "outputs", "figures", "eda")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.inference_pipeline import NovaPredictor, NOVA_LABELS, NOVA_SHORT, NOVA_COLORS

st.set_page_config(
    page_title="NOVA Food Processing Predictor",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-safe CSS for both Light & Dark Mode
st.markdown(
    """
    <style>
    /* Hide Streamlit Deploy button, menu & footer — Streamlit 1.67 selectors */
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    .stAppDeployButton,
    .stDeployButton,
    .stToolbar,
    button[kind="header"],
    #MainMenu,
    [data-testid="stMainMenu"],
    header[data-testid="stHeader"] > div:last-child,
    footer,
    .viewerBadge_container__r5tak,
    .styles_viewerBadge__CvC9N {
        display: none !important;
        visibility: hidden !important;
    }
    /* Hide top right header actions (Deploy + ⋮) */
    [data-testid="stHeader"] [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    .nova-card {
        padding: 1.2rem 1.3rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .metric-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    return NovaPredictor()


@st.cache_data
def load_tables():
    test_res = pd.read_csv(os.path.join(BENCH_DIR, "benchmark_test_results.csv"))
    val_res = pd.read_csv(os.path.join(BENCH_DIR, "benchmark_validation_results.csv"))
    per_cls = pd.read_csv(os.path.join(BENCH_DIR, "per_class_metrics.csv"))
    ablation = pd.read_csv(os.path.join(EXTRA_DIR, "ablation_study_results.csv"))
    err_pairs = pd.read_csv(os.path.join(EXTRA_DIR, "error_pair_summary.csv"))
    err_examples = pd.read_csv(os.path.join(EXTRA_DIR, "error_examples_detailed.csv"))
    perm_imp = pd.read_csv(os.path.join(EXTRA_DIR, "permutation_importance.csv"))
    test_samples = pd.read_csv(os.path.join(DATA_DIR, "test_metadata.csv"), dtype={"code": str})
    raw_clean = pd.read_csv(os.path.join(DATA_DIR, "nova_cleaned_final.csv"), dtype={"code": str})
    with open(os.path.join(DATA_DIR, "preprocessing_metadata.json"), "r", encoding="utf-8") as f:
        prep_meta = json.load(f)
    with open(os.path.join(EXTRA_DIR, "extra_analysis_summary.json"), "r", encoding="utf-8") as f:
        extra_sum = json.load(f)
    with open(os.path.join(BASE_DIR, "models", "model_registry.json"), "r", encoding="utf-8") as f:
        reg_full = json.load(f)
    return {
        "test_res": test_res,
        "val_res": val_res,
        "per_cls": per_cls,
        "ablation": ablation,
        "err_pairs": err_pairs,
        "err_examples": err_examples,
        "perm_imp": perm_imp,
        "test_samples": test_samples,
        "raw_clean": raw_clean,
        "prep_meta": prep_meta,
        "extra_sum": extra_sum,
        "pca_n95": reg_full.get("pca_n_components_95", 91),
    }


predictor = load_predictor()
tables = load_tables()

# Presets covering all 4 NOVA classes + blank Custom Input
PRESETS = {
    "Custom Input": {
        "product_name": "Custom Food Product",
        "energy_kcal_100g": 0.0, "fat_100g": 0.0, "saturated_fat_100g": 0.0,
        "carbohydrates_100g": 0.0, "sugars_100g": 0.0, "fiber_100g": 0.0,
        "proteins_100g": 0.0, "salt_100g": 0.0, "sodium_100g": 0.0,
        "additives_n": 0, "ingredients_n": 1,
        "ingredients_text": "",
        "additives_tags": "",
        "categories_tags": "",
        "countries_tags": "en:united-states",
    },
    "NOVA 1 Sample — Chamomile Herbal Tea": {
        "product_name": "Chamomile Herbal Tea",
        "energy_kcal_100g": 0.0, "fat_100g": 0.0, "saturated_fat_100g": 0.0,
        "carbohydrates_100g": 0.0, "sugars_100g": 0.0, "fiber_100g": 0.0,
        "proteins_100g": 0.0, "salt_100g": 0.0, "sodium_100g": 0.0,
        "additives_n": 0, "ingredients_n": 1,
        "ingredients_text": "Chamomile flowers.",
        "additives_tags": "",
        "categories_tags": "en:beverages,en:teas,en:herbal-teas",
        "countries_tags": "en:united-states",
    },
    "NOVA 2 Sample — 100% Pure Canola Oil": {
        "product_name": "100% Pure Canola Oil",
        "energy_kcal_100g": 884.0, "fat_100g": 100.0, "saturated_fat_100g": 7.0,
        "carbohydrates_100g": 0.0, "sugars_100g": 0.0, "fiber_100g": 0.0,
        "proteins_100g": 0.0, "salt_100g": 0.0, "sodium_100g": 0.0,
        "additives_n": 0, "ingredients_n": 1,
        "ingredients_text": "100% canola oil.",
        "additives_tags": "",
        "categories_tags": "en:fats,en:vegetable-fats,en:vegetable-oils",
        "countries_tags": "en:united-states",
    },
    "NOVA 3 Sample — Salted Roasted Peanuts": {
        "product_name": "Roasted & Salted Peanuts",
        "energy_kcal_100g": 585.0, "fat_100g": 49.0, "saturated_fat_100g": 7.0,
        "carbohydrates_100g": 16.0, "sugars_100g": 4.0, "fiber_100g": 8.5,
        "proteins_100g": 26.0, "salt_100g": 1.1, "sodium_100g": 0.44,
        "additives_n": 0, "ingredients_n": 3,
        "ingredients_text": "Peanuts, peanut oil, sea salt.",
        "additives_tags": "",
        "categories_tags": "en:plant-based-foods,en:nuts,en:roasted-peanuts",
        "countries_tags": "en:france",
    },
    "NOVA 4 Sample — Flavored Cereal & Soda": {
        "product_name": "Apple Cinnamon Sweetened Cereal",
        "energy_kcal_100g": 380.0, "fat_100g": 3.5, "saturated_fat_100g": 0.5,
        "carbohydrates_100g": 82.0, "sugars_100g": 32.0, "fiber_100g": 6.0,
        "proteins_100g": 7.0, "salt_100g": 1.2, "sodium_100g": 0.48,
        "additives_n": 3, "ingredients_n": 14,
        "ingredients_text": "Whole grain oat flour, sugar, corn syrup, canola oil, salt, natural flavor, vanillin, bht (preservative), caramel color.",
        "additives_tags": "en:e150d,en:e321,en:e341",
        "categories_tags": "en:breakfasts,en:cereals-and-their-products,en:breakfast-cereals",
        "countries_tags": "en:united-states",
    },
}

NOVA_SIMPLE_DESC = {
    1: "Whole foods in natural form (e.g., fresh fruit, oats, plain milk, herbal tea).",
    2: "Extracted cooking basics used at home (e.g., oils, butter, sugar, salt, flour).",
    3: "Simple foods preserved or seasoned with oil, salt, or sugar (e.g., salted nuts, canned beans).",
    4: "Industrial packaged formulations with flavorings, syrups, colors, or emulsifiers.",
}

# Dynamic dataset & champion stats for UI labels
_n_total = int(tables["prep_meta"]["total_samples"])
_n_train = int(tables["prep_meta"]["train_samples"])
_n_test = int(tables["prep_meta"]["test_samples"])
_champ_row = tables["test_res"].sort_values("Test Macro F1", ascending=False).iloc[0]
_champ_acc = float(_champ_row["Test Accuracy (%)"])
_champ_f1 = float(_champ_row["Test Macro F1"])
_champ_errs = int(round((100.0 - _champ_acc) / 100.0 * _n_test))

# Sidebar Navigation & Model Selector
st.sidebar.title("🥗 NOVA Classifier")
st.sidebar.caption("Predicts how processed a food is (NOVA 1–4) from package labels.")

model_options = [m for m in predictor.registry.keys() if not m.startswith("01.")]
default_model = str(_champ_row["Model"])
default_idx = model_options.index(default_model) if default_model in model_options else 0
selected_model = st.sidebar.selectbox(
    "Choose AI Model",
    options=model_options,
    index=default_idx,
    help=f"Top model: {_champ_row['Model']} ({_champ_acc:.2f}% right on {_n_test:,} unseen foods).",
)

sel_meta = predictor.registry[selected_model]
st.sidebar.metric(
    "Correct on Unseen Foods",
    f"{sel_meta['test_accuracy']:.2f}%",
    help=f"Share of {_n_test:,} never-before-seen test products guessed right.",
)
st.sidebar.metric(
    "Balanced Score (Macro-F1)",
    f"{sel_meta['test_macro_f1']:.4f}",
    help="Official project score (0 to 1) giving equal weight to rare NOVA 2 foods and common NOVA 4 snacks.",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Quick NOVA Guide:**\n"
    "- 🟢 **NOVA 1:** Unprocessed *(apple, plain milk)*\n"
    "- 🔵 **NOVA 2:** Cooking basics *(oil, sugar, salt)*\n"
    "- 🟠 **NOVA 3:** Processed *(salted nuts, canned food)*\n"
    "- 🔴 **NOVA 4:** Ultra-processed *(soda, chips, flavorings)*"
)
with st.sidebar.expander("ℹ️ About Data & Split"):
    st.caption(
        f"**Source:** Open Food Facts (ODbL 1.0)\n\n"
        f"**Clean Dataset:** {_n_total:,} foods\n\n"
        f"**Train / Test Split:** {_n_train:,} / {_n_test:,} (80/20 with zero shared brand names or recipes)."
    )

st.title("🥗 How Processed Is This Food? (NOVA Classifier)")
st.markdown(
    "Enter any packaged food's **nutrition facts** and **ingredients** to predict its **NOVA processing group (1–4)** "
    f"and inspect our **{len(tables['test_res'])}-model benchmark & analysis**."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Check a Food Item",
    "📂 Score a CSV File",
    f"📊 Model Benchmarks ({len(tables['test_res'])} Models)",
    "🔬 Extra Analysis (A, E, F)",
])

# ==============================================================================
# TAB 1: LIVE PRODUCT PREDICTOR
# ==============================================================================
with tab1:
    col_left, col_right = st.columns([1.08, 1.05], gap="large")

    with col_left:
        st.subheader("1. Choose Preset or Test-Set Sample")
        input_mode = st.radio(
            "Input Source",
            ["Preset Example / Custom Form", "Load Real Unseen Product from Test Set"],
            horizontal=True,
        )

        if input_mode == "Load Real Unseen Product from Test Set":
            test_sub = tables["test_samples"].dropna(subset=["product_name"]).head(300)
            sample_choice = st.selectbox(
                f"Pick an unseen product from the {_n_test:,}-item Test Set",
                options=test_sub["code"].tolist(),
                format_func=lambda c: f"{test_sub.loc[test_sub['code']==c, 'product_name'].values[0]} (True NOVA {test_sub.loc[test_sub['code']==c, 'nova_group'].values[0]})",
            )
            full_row = tables["raw_clean"][tables["raw_clean"]["code"] == sample_choice].iloc[0]
            defaults = full_row.to_dict()
            true_label_info = int(full_row["nova_group"])
            src_key = f"test_{sample_choice}"
        else:
            preset_name = st.selectbox("Quick Preset", list(PRESETS.keys()), index=4)
            defaults = PRESETS[preset_name]
            true_label_info = None
            src_key = f"preset_{preset_name}"

        st.subheader("2. Package Information")
        product_name = st.text_input(
            "Product Name",
            value=str(defaults.get("product_name", "")),
            key=f"pname_{src_key}",
        )
        ingredients_text = st.text_area(
            "Ingredients Text (as printed on package)",
            value="" if pd.isna(defaults.get("ingredients_text")) else str(defaults.get("ingredients_text", "")),
            height=90,
            key=f"ingtxt_{src_key}",
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            kcal = st.number_input("Energy (kcal/100g)", 0.0, 1000.0, float(defaults["energy_kcal_100g"]) if pd.notna(defaults.get("energy_kcal_100g")) else 0.0, key=f"kcal_{src_key}")
            fat = st.number_input("Fat (g/100g)", 0.0, 100.0, float(defaults["fat_100g"]) if pd.notna(defaults.get("fat_100g")) else 0.0, key=f"fat_{src_key}")
            sat_fat = st.number_input("Saturated Fat (g/100g)", 0.0, 100.0, float(defaults["saturated_fat_100g"]) if pd.notna(defaults.get("saturated_fat_100g")) else 0.0, key=f"sfat_{src_key}")
        with c2:
            carbs = st.number_input("Carbohydrates (g/100g)", 0.0, 100.0, float(defaults["carbohydrates_100g"]) if pd.notna(defaults.get("carbohydrates_100g")) else 0.0, key=f"carb_{src_key}")
            sugars = st.number_input("Sugars (g/100g)", 0.0, 100.0, float(defaults["sugars_100g"]) if pd.notna(defaults.get("sugars_100g")) else 0.0, key=f"sug_{src_key}")
            fiber = st.number_input("Fiber (g/100g)", 0.0, 100.0, float(defaults["fiber_100g"]) if pd.notna(defaults.get("fiber_100g")) else 0.0, key=f"fib_{src_key}")
        with c3:
            proteins = st.number_input("Proteins (g/100g)", 0.0, 100.0, float(defaults["proteins_100g"]) if pd.notna(defaults.get("proteins_100g")) else 0.0, key=f"prot_{src_key}")
            salt = st.number_input("Salt (g/100g)", 0.0, 100.0, float(defaults["salt_100g"]) if pd.notna(defaults.get("salt_100g")) else 0.0, key=f"salt_{src_key}")
            sodium = st.number_input("Sodium (g/100g)", 0.0, 40.0, float(defaults["sodium_100g"]) if pd.notna(defaults.get("sodium_100g")) else 0.0, key=f"sod_{src_key}")

        c4, c5 = st.columns(2)
        with c4:
            additives_n = st.number_input("Number of Additives", 0, 100, int(defaults["additives_n"]) if pd.notna(defaults.get("additives_n")) else 0, key=f"addn_{src_key}")
        with c5:
            ingredients_n = st.number_input("Number of Ingredients", 0, 500, int(defaults["ingredients_n"]) if pd.notna(defaults.get("ingredients_n")) else 1, key=f"ingn_{src_key}")

        with st.expander("🏷️ Optional Label Tags (E-Numbers, Category, Country)"):
            additives_tags = st.text_input(
                "Additive E-Numbers",
                value="" if pd.isna(defaults.get("additives_tags")) else str(defaults.get("additives_tags", "")),
                help="Comma-separated additive tags, e.g. en:e150d,en:e321",
                key=f"addt_{src_key}",
            )
            categories_tags = st.text_input(
                "Food Category Tags",
                value="" if pd.isna(defaults.get("categories_tags")) else str(defaults.get("categories_tags", "")),
                help="Comma-separated category tags, e.g. en:breakfast-cereals",
                key=f"catt_{src_key}",
            )
            countries_tags = st.text_input(
                "Country Sold In",
                value="" if pd.isna(defaults.get("countries_tags")) else str(defaults.get("countries_tags", "en:united-states")),
                key=f"cntt_{src_key}",
            )
        compare_all = st.checkbox("Compare top 5 models side-by-side on this product", value=False)

    raw_input = pd.DataFrame([{
        "product_name": product_name,
        "energy_kcal_100g": kcal,
        "fat_100g": fat,
        "saturated_fat_100g": sat_fat,
        "carbohydrates_100g": carbs,
        "sugars_100g": sugars,
        "fiber_100g": fiber,
        "proteins_100g": proteins,
        "salt_100g": salt,
        "sodium_100g": sodium,
        "additives_n": additives_n,
        "additives_tags": additives_tags,
        "ingredients_n": ingredients_n,
        "ingredients_text": ingredients_text,
        "categories_tags": categories_tags,
        "countries_tags": countries_tags,
    }])

    pred_arr, prob_arr, X_feat = predictor.predict(raw_input, selected_model)
    pred_cls = int(pred_arr[0])
    probs = prob_arr[0]

    with col_right:
        st.subheader("3. Result & Confidence")
        card_color = NOVA_COLORS[pred_cls]
        st.markdown(
            f"""
            <div class="nova-card" style="background:{card_color}1A; border:1px solid {card_color}55; border-left:8px solid {card_color};">
                <h3 style="margin:0; color:{card_color};">{NOVA_LABELS[pred_cls]}</h3>
                <p style="margin:0.35rem 0 0 0; font-size:0.95rem;">{NOVA_SIMPLE_DESC[pred_cls]}</p>
                <p style="margin:0.45rem 0 0 0; font-size:0.95rem;">
                    <b>Model:</b> {selected_model} &nbsp;|&nbsp;
                    <b>Confidence:</b> {probs[pred_cls - 1]*100:.1f}%
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if true_label_info is not None:
            if pred_cls == true_label_info:
                st.success(f"Matches Open Food Facts ground truth: **NOVA {true_label_info}**")
            else:
                st.warning(f"Dataset ground truth is **NOVA {true_label_info}**, while model predicted **NOVA {pred_cls}**.")

        # Probability Bar Chart
        prob_df = pd.DataFrame({
            "NOVA Class": [f"NOVA {k} ({NOVA_SHORT[k]})" for k in [1, 2, 3, 4]],
            "Probability (%)": np.round(probs * 100, 2),
        })
        fig_prob = go.Figure(
            go.Bar(
                x=prob_df["Probability (%)"],
                y=prob_df["NOVA Class"],
                orientation="h",
                marker_color=[NOVA_COLORS[k] for k in [1, 2, 3, 4]],
                text=[f"{v:.1f}%" for v in prob_df["Probability (%)"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_prob.update_layout(
            showlegend=False,
            height=250,
            margin=dict(l=10, r=42, t=15, b=20),
            xaxis=dict(title="Probability (%)", range=[0, 122]),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_prob, width="stretch")

        # Live Feature Triggers / Explainability
        st.subheader("4. Clues Found in the Food Label")
        row_feat = X_feat.iloc[0]
        trigger_flags = [
            ("Flavoring / Aroma Detected", int(row_feat["has_flavoring"]) == 1, "#e74c3c"),
            ("Sweeteners / Syrups / Maltodextrin", int(row_feat["has_sweetener_syrup"]) == 1, "#e74c3c"),
            ("Emulsifiers / Gums / Modified Starch", int(row_feat["has_emulsifier_gum"]) == 1, "#e74c3c"),
            ("Cosmetic E-Number Additive", int(row_feat["has_cosmetic_additive"]) == 1, "#e74c3c"),
            ("Preservatives / Colorants", int(row_feat["has_preservative_color"]) == 1, "#f39c12"),
            ("Refined / Hydrogenated Oils", int(row_feat["has_refined_oil"]) == 1, "#f39c12"),
            ("Protein Isolates / Extracts", int(row_feat["has_protein_isolate"]) == 1, "#f39c12"),
            ("High Sugar (>15g/100g)", int(row_feat["is_high_sugar"]) == 1, "#f39c12"),
            ("High Sodium (>0.6g/100g)", int(row_feat["is_high_sodium"]) == 1, "#f39c12"),
        ]
        active_pills = [
            f"<span class='metric-pill' style='background:{c}22; color:{c}; border:1px solid {c};'>⚠️ {lbl}</span>"
            for lbl, flag, c in trigger_flags if flag
        ]
        if active_pills:
            st.markdown("".join(active_pills), unsafe_allow_html=True)
        else:
            st.info("No industrial processing markers (additives, flavorings, syrups, or emulsifiers) found.")

        st.caption(
            f"Sugar share of carbs: `{row_feat['sugar_to_carb_ratio']*100:.0f}%` | "
            f"Saturated fat share: `{row_feat['sat_fat_to_fat_ratio']*100:.0f}%` | "
            f"Ingredients listed: `{int(row_feat['ing_comma_count'])}`"
        )

        if compare_all:
            st.subheader("5. Cross-Model Consensus Check")
            cmp_models = [
                "14. LightGBM + XGBoost (Sparse 65/35)",
                "12. LightGBM (Sparse TF-IDF)",
                "13. XGBoost (Sparse TF-IDF)",
                "09. LightGBM",
                "08. XGBoost (NVIDIA CUDA)",
            ]
            cmp_rows = []
            for cm_name in cmp_models:
                if cm_name in predictor.registry:
                    p_c, pr_c, _ = predictor.predict(raw_input, cm_name)
                    cmp_rows.append({
                        "Model": cm_name,
                        "Predicted NOVA": f"NOVA {int(p_c[0])} ({NOVA_SHORT[int(p_c[0])]})",
                        "Confidence": f"{pr_c[0][int(p_c[0]) - 1]*100:.1f}%",
                    })
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

# ==============================================================================
# TAB 2: BATCH CSV SCORING
# ==============================================================================
with tab2:
    st.subheader("📂 Batch NOVA Prediction from CSV")
    st.write(
        "Upload a CSV containing product columns (`product_name`, `energy_kcal_100g`, `fat_100g`, "
        "`sugars_100g`, `additives_n`, `ingredients_text`, `categories_tags`, etc.) to score multiple items at once."
    )

    sample_download = tables["raw_clean"].head(25).drop(columns=["nova_group"], errors="ignore")
    st.download_button(
        "⬇️ Download 25-Product Sample CSV Template",
        data=sample_download.to_csv(index=False).encode("utf-8"),
        file_name="sample_products_for_nova.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload food products CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            if batch_df.empty:
                st.warning("Uploaded CSV is empty. Please upload at least 1 product row.")
            else:
                st.write(f"Loaded **{len(batch_df):,}** products. Running **{selected_model}**...")
                b_preds, b_probs, _ = predictor.predict(batch_df, selected_model)
                out_df = batch_df.copy()
                out_df["predicted_nova_group"] = b_preds
                out_df["predicted_label"] = [NOVA_SHORT[int(x)] for x in b_preds]
                out_df["confidence_pct"] = np.round(np.max(b_probs, axis=1) * 100, 2)
                display_cols = [c for c in ["code", "product_name"] if c in out_df.columns] + [
                    "predicted_nova_group", "predicted_label", "confidence_pct"
                ]
                if len(out_df) > 50:
                    st.success(f"Scored all **{len(out_df):,}** rows! Previewing the first 50 rows below — download the CSV button for all **{len(out_df):,}** predictions.")
                else:
                    st.success(f"Scored all **{len(out_df):,}** rows!")
                st.dataframe(out_df[display_cols].head(50), width="stretch", hide_index=True)
                st.download_button(
                    f"⬇️ Download All {len(out_df):,} Scored Predictions (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="nova_batch_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not score uploaded CSV: {exc}")

# ==============================================================================
# TAB 3: MODEL BENCHMARKS
# ==============================================================================
with tab3:
    st.subheader(f"📊 Model Comparison Leaderboard ({len(tables['test_res'])} Models tested on {_n_test:,} unseen foods)")
    st.info(
        "**Plain-English Guide:** **Test Accuracy** = % of foods guessed right · "
        "**Macro-F1** = fair 0–1 score across all 4 NOVA types *(official ranking metric)* · "
        "**5-Fold CV** = stability across 5 different data splits."
    )
    merged_bench = tables["test_res"].merge(tables["val_res"], on="Model", how="left")
    merged_bench = merged_bench.sort_values("Test Macro F1", ascending=False)

    ctrl1, ctrl2 = st.columns([1.4, 1.0])
    with ctrl1:
        bench_scope = st.radio(
            "Rows Shown",
            ["Top 6 Contenders", f"All {len(merged_bench)} Models"],
            horizontal=True,
        )
    with ctrl2:
        show_all_cols = st.checkbox("Show all 15 detailed metrics", value=False)

    bench_view = merged_bench.head(6) if bench_scope == "Top 6 Contenders" else merged_bench
    if not show_all_cols:
        bench_view = bench_view[[
            "Model",
            "Test Accuracy (%)",
            "Test Macro F1",
            "Val Accuracy Mean (%)",
            "Training Time (s)",
            "Model Size (MB)",
        ]].rename(columns={"Val Accuracy Mean (%)": "5-Fold CV Acc (%)"})
    st.dataframe(bench_view, width="stretch", hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        df_bar = bench_view.sort_values("Test Macro F1")
        fig_f1 = go.Figure(
            go.Bar(
                x=df_bar["Test Macro F1"],
                y=df_bar["Model"],
                orientation="h",
                marker=dict(
                    color=df_bar["Test Accuracy (%)"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Acc (%)"),
                ),
                text=[f"{v:.4f}" for v in df_bar["Test Macro F1"]],
                textposition="auto",
                hovertemplate="%{y}<br>Macro-F1: %{x:.4f}<extra></extra>",
            )
        )
        fig_f1.update_layout(
            height=420,
            title="Test Macro-F1 Ranking",
            xaxis=dict(title="Test Macro F1", range=[0.85 if bench_scope == "Top 6 Contenders" else 0, 1.05]),
            margin=dict(l=10, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_f1, width="stretch")
    with b2:
        fig_eff = px.scatter(
            merged_bench[merged_bench["Test Macro F1"] > 0.5],
            x="Inference Time (ms)",
            y="Test Macro F1",
            size="Model Size (MB)",
            color="Model",
            hover_data=["Test Accuracy (%)", "Training Time (s)"],
            title="Efficiency Trade-Off: Macro-F1 vs. Inference Time & Size",
        )
        fig_eff.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_eff, width="stretch")

    st.subheader("Per-Class Precision, Recall & F1 (Champion Default)")
    cls_options = merged_bench["Model"].tolist() + ["All Models"]
    cls_filter = st.selectbox("Inspect Model", cls_options, index=0)
    pc_df = tables["per_cls"] if cls_filter == "All Models" else tables["per_cls"][tables["per_cls"]["Model"] == cls_filter]
    st.dataframe(pc_df, width="stretch", hide_index=True)

    st.image(os.path.join(PLOT_DIR, "best_model_confusion_matrix.png"), caption=f"Champion Model Confusion Matrix ({_champ_acc:.2f}% Acc | ~{_champ_errs:,} Errors)", width="stretch")
    with st.expander(f"📐 View Baseline {len(tables['test_res']) - 3}-Model Diagnostic Plots (PCA Scree, DT Tuning, Confusion Grid)"):
        p1, p2 = st.columns(2)
        with p1:
            st.image(os.path.join(PLOT_DIR, "pca_scree_plot.png"), caption=f"PCA Explained Variance ({tables['pca_n95']} comps >= 95%)", width="stretch")
            st.image(os.path.join(PLOT_DIR, "dt_tuning_justification.png"), caption="Decision Tree Depth & Pruning Tuning", width="stretch")
        with p2:
            st.image(os.path.join(PLOT_DIR, "all_models_confusion_matrices.png"), caption=f"Confusion Matrices Across All {len(tables['test_res']) - 3} Base Dense Models", width="stretch")

# ==============================================================================
# TAB 4: EXTRA ANALYSIS & INSIGHTS (STEP 5)
# ==============================================================================
with tab4:
    st.subheader("🔬 Extra Analysis & Insights (6 / 20 Rubric Marks)")
    st.caption(
        "Three deeper investigations required by the project rubric: which food-label parts help most (Activity A), "
        "why remaining errors happen (Activity E), and which clues drive predictions + 2D separation (Activity F)."
    )

    _esum = tables["extra_sum"]
    _ing_abl = tables["ablation"][(tables["ablation"]["Feature_Set"] == "3. Ingredients Only") & (tables["ablation"]["Model"] == "LightGBM")]["Test_Accuracy_Pct"].values[0]
    _top_perm = tables["perm_imp"].iloc[0]["Feature"]
    _cons5 = int(_esum["consensus_errors_all5_models"])
    _c_right = float(_esum["mean_confidence_correct"]) * 100
    _c_wrong = float(_esum["mean_confidence_wrong"]) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Single Label Part", "Ingredients List", f"{_ing_abl:.2f}% accurate alone")
    k2.metric("Strongest Word Clue", str(_top_perm), "Biggest score drop if hidden")
    k3.metric("Hard Label-Noise Cases", f"{_cons5:,} / {_n_test:,} ({_cons5/_n_test*100:.1f}%)", "Missed by all 5 top models")
    k4.metric("Confidence (Right vs Wrong)", f"{_c_right:.1f}% vs {_c_wrong:.1f}%", "Clear uncertainty signal")

    sub_abl, sub_err, sub_imp = st.tabs([
        "🧩 Activity A · Ablation (What Matters)",
        "🔍 Activity E · Error Analysis",
        "🎯 Activity F · Clues & 2D Map",
    ])

    with sub_abl:
        st.write("**What this shows:** How accurate LightGBM is when given only one part of a food label at a time.")
        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.image(os.path.join(EXTRA_FIG_DIR, "1_ablation_macro_f1.png"), caption="Macro-F1 Across Input Modalities", width="stretch")
        with a2:
            st.image(os.path.join(EXTRA_FIG_DIR, "2_ablation_per_class_f1.png"), caption="LightGBM Per-Class F1 Heatmap", width="stretch")

        with st.expander("📋 View Ablation Metrics Table (LightGBM Summary & Full 28 Rows)"):
            lgb_abl = tables["ablation"][tables["ablation"]["Model"] == "LightGBM"][
                ["Feature_Set", "Num_Features", "Test_Accuracy_Pct", "Test_Macro_F1"]
            ]
            st.markdown("**LightGBM Modality Summary**")
            st.dataframe(lgb_abl, width="stretch", hide_index=True)
            st.markdown("**All 4 Model Families (28 Evaluations)**")
            st.dataframe(tables["ablation"], width="stretch", hide_index=True)

    with sub_err:
        st.write("**What this shows:** Most errors occur between **NOVA 3 (processed)** and **NOVA 4 (ultra-processed)**, especially when additive counts or nutrients are missing on the label.")
        e1, e2 = st.columns([1.25, 1.0], gap="large")
        with e1:
            st.image(os.path.join(EXTRA_FIG_DIR, "3_error_analysis_patterns.png"), caption="Top Confusion Transitions & Characteristic Error Rates", width="stretch")
        with e2:
            st.markdown("**Top 5 Misclassification Pairs**")
            st.dataframe(tables["err_pairs"].head(5), width="stretch", hide_index=True)

        with st.expander("📝 View Top 15 High-Confidence Consensus Errors (Probable Label Noise in Open Food Facts)"):
            st.dataframe(tables["err_examples"].head(15), width="stretch", hide_index=True)

    with sub_imp:
        st.write("**What this shows:** Which clues the model relies on most, and a 2D map showing how the 4 NOVA food groups cluster together.")
        diag_view = st.radio(
            "Select View",
            ["Top Label Clues & Group Share", "2D Food Map & Confidence Check"],
            horizontal=True,
        )
        f1, f2 = st.columns(2, gap="large")
        if diag_view == "Top Label Clues & Group Share":
            with f1:
                st.image(os.path.join(EXTRA_FIG_DIR, "4_feature_group_importance.png"), caption="Feature Group Importance Share Across Models", width="stretch")
            with f2:
                st.image(os.path.join(EXTRA_FIG_DIR, "5_top_20_features_lightgbm.png"), caption="Top 20 Split Features in LightGBM", width="stretch")
            with st.expander("📊 Top 10 Features by Test-Set Permutation Importance (Macro-F1 Drop when Shuffled)"):
                st.dataframe(tables["perm_imp"].head(10), width="stretch", hide_index=True)
        else:
            with f1:
                st.image(os.path.join(EXTRA_FIG_DIR, "6_2d_class_separation_pca_tsne.png"), caption="2D PCA & t-SNE Product Clustering", width="stretch")
            with f2:
                st.image(os.path.join(EXTRA_FIG_DIR, "7_prediction_confidence_calibration.png"), caption="Confidence Calibration: Correct vs. Wrong", width="stretch")
