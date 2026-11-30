"""
inference_pipeline.py
---------------------
Shared, zero-drift preprocessing & inference helper for the NOVA UI and batch scoring.
Replicates the exact Step 3 feature transformations using the train-fitted .joblib artifacts.
Supports the dense 125-SVD pipeline (models 01-11) and our richer 6,976-feature
sparse TF-IDF + domain pipeline (non-neural models 12-14):
  - 12. LightGBM (Sparse TF-IDF)
  - 13. XGBoost (Sparse TF-IDF)
  - 14. LightGBM + XGBoost (Sparse 65/35)
"""

import os
import re
import json
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(MODEL_DIR, "preprocessors")

# Models using the sparse TF-IDF ColumnTransformer (not the dense SVD pipeline)
SPARSE_MODELS = {
    "12. LightGBM (Sparse TF-IDF)",
    "13. XGBoost (Sparse TF-IDF)",
    "14. LightGBM + XGBoost (Sparse 65/35)",
}
CHAMPION_MODEL = "12. LightGBM (Sparse TF-IDF)"

SPARSE_RAW_NUMERIC = [
    "energy_kcal_100g", "fat_100g", "saturated_fat_100g",
    "carbohydrates_100g", "sugars_100g", "fiber_100g",
    "proteins_100g", "salt_100g", "sodium_100g",
    "additives_n", "ingredients_n",
]

SPARSE_DOMAIN_FLAGS = [
    "ing_char_len", "ing_comma_count", "cat_count",
    "has_flavoring", "has_sweetener_syrup", "has_emulsifier_gum",
    "has_preservative_color", "has_refined_oil", "has_protein_isolate",
    "has_cosmetic_additive",
]

SPARSE_ENG_NUMERIC = SPARSE_RAW_NUMERIC + SPARSE_DOMAIN_FLAGS


def _tag_words(s: str) -> str:
    """Convert comma-separated Open Food Facts tags to space-separated tokens."""
    return " ".join(
        re.sub(r"[^\w]+", "_", t.casefold()).strip("_")
        for t in str(s or "").split(",")
        if t.strip()
    )


def _extract_domain_flags(ing_l: pd.Series, add_l: pd.Series, cat_l: pd.Series) -> dict[str, pd.Series | np.ndarray]:
    """Compute shared ingredient/additive/category processing markers."""
    return {
        "ing_char_len": ing_l.str.len(),
        "ing_comma_count": np.where(ing_l == "", 0, ing_l.str.count(",") + 1),
        "cat_count": np.where(cat_l.isin(["", "en:null"]), 0, cat_l.str.count(",") + 1),
        "has_flavoring": ing_l.str.contains(r"flavo[u]?r|ar[oô]m[ae]|essence|vanillin", regex=True).astype(int),
        "has_sweetener_syrup": ing_l.str.contains(
            r"syrup|sirop|fructose|glucose|dextrose|maltodextrin|sucralose|aspartame|acesulfame|stevia|sorbitol|xylitol|invert sugar|corn starch",
            regex=True,
        ).astype(int),
        "has_emulsifier_gum": ing_l.str.contains(
            r"lecithin|l[eé]cithine|emulsifier|[eé]mulsifiant|stabilizer|stabilisant|xanthan|guar|carrageenan|pectin|diglyceride|polysorbate|modified.*starch|amidon modifi",
            regex=True,
        ).astype(int),
        "has_preservative_color": ing_l.str.contains(
            r"preservative|conservateur|benzoate|sorbate|nitrite|sulfite|colou?r|colorant|caramel|annatto|citric acid|acide citrique|ascorbic",
            regex=True,
        ).astype(int),
        "has_refined_oil": ing_l.str.contains(
            r"palm oil|huile de palme|hydrogenated|hydrog[eé]n|shortening|margarine|rapeseed|soybean oil|sunflower oil",
            regex=True,
        ).astype(int),
        "has_protein_isolate": ing_l.str.contains(
            r"isolate|isolat|hydrolyzed|hydrolys|whey|casein|yeast extract|extrait de levure|soy protein|milk powder|skimmed milk",
            regex=True,
        ).astype(int),
        "has_cosmetic_additive": add_l.str.contains(r"e1\d\d|e322|e4\d\d|e5\d\d|e6\d\d|e95\d", regex=True).astype(int),
    }


def build_sparse_raw_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare the raw DataFrame expected by sparse_tfidf_preprocessor.joblib."""
    out = pd.DataFrame(index=raw_df.index)
    for col in SPARSE_RAW_NUMERIC:
        vals = raw_df[col] if col in raw_df.columns else np.nan
        out[col] = pd.to_numeric(vals, errors="coerce")

    ing = (raw_df["ingredients_text"] if "ingredients_text" in raw_df.columns else pd.Series("", index=raw_df.index)).fillna("").astype(str)
    add = (raw_df["additives_tags"] if "additives_tags" in raw_df.columns else pd.Series("", index=raw_df.index)).fillna("").astype(str)
    cat = (raw_df["categories_tags"] if "categories_tags" in raw_df.columns else pd.Series("", index=raw_df.index)).fillna("").astype(str)
    pname = (raw_df["product_name"] if "product_name" in raw_df.columns else pd.Series("", index=raw_df.index)).fillna("").astype(str)

    flags = _extract_domain_flags(ing.str.lower(), add.str.lower(), cat.str.lower())
    for k, v in flags.items():
        out[k] = v

    out["ingredients_text"] = ing
    out["additives_tags"] = add.map(_tag_words)
    out["categories_tags"] = cat.map(_tag_words)
    out["product_name"] = pname
    return out

NOVA_LABELS = {
    1: "NOVA 1 — Unprocessed or Minimally Processed",
    2: "NOVA 2 — Processed Culinary Ingredients",
    3: "NOVA 3 — Processed Foods",
    4: "NOVA 4 — Ultra-Processed Food & Drink Products",
}

NOVA_SHORT = {
    1: "Unprocessed / Minimal",
    2: "Culinary Ingredient",
    3: "Processed Food",
    4: "Ultra-Processed",
}

NOVA_COLORS = {
    1: "#2ecc71",
    2: "#3498db",
    3: "#f39c12",
    4: "#e74c3c",
}


class NovaPredictor:
    """Loads saved preprocessing transformers and trained models for live inference."""

    def __init__(self):
        with open(os.path.join(DATA_DIR, "preprocessing_metadata.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(os.path.join(MODEL_DIR, "model_registry.json"), "r", encoding="utf-8") as f:
            self.registry = json.load(f)["models"]

        self.feature_names = self.meta["feature_names"]
        self.imputer = joblib.load(os.path.join(PREPROC_DIR, "imputer.joblib"))
        self.scaler = joblib.load(os.path.join(PREPROC_DIR, "scaler.joblib"))
        self.tfidf_ing = joblib.load(os.path.join(PREPROC_DIR, "tfidf_ing.joblib"))
        self.svd_ing = joblib.load(os.path.join(PREPROC_DIR, "svd_ing.joblib"))
        self.tfidf_cat = joblib.load(os.path.join(PREPROC_DIR, "tfidf_cat.joblib"))
        self.svd_cat = joblib.load(os.path.join(PREPROC_DIR, "svd_cat.joblib"))
        self.tfidf_add = joblib.load(os.path.join(PREPROC_DIR, "tfidf_add.joblib"))
        self.svd_add = joblib.load(os.path.join(PREPROC_DIR, "svd_add.joblib"))
        self._sparse_ct = None
        self._model_cache = {}

    def _get_sparse_ct(self):
        """Lazy-load the sparse TF-IDF ColumnTransformer."""
        if self._sparse_ct is None:
            self._sparse_ct = joblib.load(
                os.path.join(PREPROC_DIR, "sparse_tfidf_preprocessor.joblib")
            )
        return self._sparse_ct

    @staticmethod
    def _force_cpu_if_xgb(est):
        """Recursively switch any XGBClassifier (standalone or inside VotingClassifier) to CPU."""
        if est is None:
            return
        if "xgb" in type(est).__name__.lower() and hasattr(est, "get_booster"):
            est.set_params(device="cpu")
            est.get_booster().set_param({"device": "cpu"})
        for attr in ("estimators_", "estimators"):
            sub = getattr(est, attr, None)
            if isinstance(sub, (list, tuple)):
                for item in sub:
                    inner = item[1] if isinstance(item, tuple) and len(item) == 2 else item
                    NovaPredictor._force_cpu_if_xgb(inner)

    def get_model(self, model_name: str):
        if model_name not in self._model_cache:
            entry = self.registry[model_name]
            # Prefer relative "file" key so paths work on any machine
            if "file" in entry:
                path = os.path.join(MODEL_DIR, entry["file"])
            else:
                path = entry["path"]
            m = joblib.load(path)
            self._force_cpu_if_xgb(m)
            self._model_cache[model_name] = m
        return self._model_cache[model_name]

    def transform_sparse(self, raw_df: pd.DataFrame):
        """
        Transform raw product DataFrame into sparse 6,976-feature matrix
        using the fitted TF-IDF + domain ColumnTransformer (models 12-14).
        Returns a scipy CSR sparse matrix.
        """
        frame = build_sparse_raw_frame(raw_df)
        ct = self._get_sparse_ct()
        return ct.transform(frame).astype("float32")

    @staticmethod
    def _clean_tags(series: pd.Series) -> pd.Series:
        return (
            series.fillna("")
            .astype(str)
            .str.lower()
            .str.replace("en:", "", regex=False)
            .str.replace(",", " ", regex=False)
        )

    def transform(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transforms raw product DataFrame into unscaled and scaled 125-feature matrices."""
        df = raw_df.copy()
        out = pd.DataFrame(index=df.index)

        raw_nums = [
            "energy_kcal_100g", "fat_100g", "saturated_fat_100g",
            "carbohydrates_100g", "sugars_100g", "fiber_100g",
            "proteins_100g", "salt_100g", "sodium_100g",
            "additives_n", "ingredients_n",
        ]
        for col in raw_nums:
            vals = df[col] if col in df.columns else np.nan
            out[col] = pd.to_numeric(vals, errors="coerce")

        for col in [
            "energy_kcal_100g", "fat_100g", "saturated_fat_100g",
            "carbohydrates_100g", "sugars_100g", "fiber_100g",
            "proteins_100g", "salt_100g", "ingredients_n",
        ]:
            out[f"miss_{col}"] = out[col].isna().astype(int)

        ing_txt = (df["ingredients_text"] if "ingredients_text" in df.columns else pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
        add_txt = (df["additives_tags"] if "additives_tags" in df.columns else pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
        cat_txt = (df["categories_tags"] if "categories_tags" in df.columns else pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
        cnt_txt = (df["countries_tags"] if "countries_tags" in df.columns else pd.Series("", index=df.index)).fillna("").astype(str).str.lower()

        flags = _extract_domain_flags(ing_txt, add_txt, cat_txt)
        out["ing_char_len"] = flags["ing_char_len"]
        out["ing_comma_count"] = flags["ing_comma_count"]
        for flag_name in (
            "has_flavoring", "has_sweetener_syrup", "has_emulsifier_gum",
            "has_preservative_color", "has_refined_oil", "has_protein_isolate",
            "has_cosmetic_additive",
        ):
            out[flag_name] = flags[flag_name]
        out["is_us_market"] = cnt_txt.str.contains("united-states", regex=False).astype(int)
        out["is_fr_market"] = cnt_txt.str.contains("france", regex=False).astype(int)
        out["cat_count"] = flags["cat_count"]

        # Impute numeric/structured block with train-fitted median imputer
        X_imp = pd.DataFrame(self.imputer.transform(out), columns=out.columns, index=df.index)

        # Nutritional ratios
        X_imp["sugar_to_carb_ratio"] = (X_imp["sugars_100g"] / (X_imp["carbohydrates_100g"] + 1e-5)).clip(0, 1)
        X_imp["sat_fat_to_fat_ratio"] = (X_imp["saturated_fat_100g"] / (X_imp["fat_100g"] + 1e-5)).clip(0, 1)
        X_imp["fiber_to_carb_ratio"] = (X_imp["fiber_100g"] / (X_imp["carbohydrates_100g"] + 1e-5)).clip(0, 1)
        X_imp["protein_to_energy_ratio"] = (X_imp["proteins_100g"] * 4.0 / (X_imp["energy_kcal_100g"] + 1.0)).clip(0, 1)
        computed_kcal = (X_imp["carbohydrates_100g"] * 4.0) + (X_imp["proteins_100g"] * 4.0) + (X_imp["fat_100g"] * 9.0)
        X_imp["macro_cal_diff"] = (X_imp["energy_kcal_100g"] - computed_kcal).clip(-200, 200)
        X_imp["has_additives"] = (X_imp["additives_n"] > 0).astype(int)
        X_imp["is_high_sugar"] = (X_imp["sugars_100g"] > 15.0).astype(int)
        X_imp["is_high_sodium"] = (X_imp["sodium_100g"] > 0.6).astype(int)

        # Unsupervised SVD projections
        ing_svd = self.svd_ing.transform(self.tfidf_ing.transform(ing_txt))
        cat_svd = self.svd_cat.transform(self.tfidf_cat.transform(self._clean_tags(cat_txt)))
        add_svd = self.svd_add.transform(self.tfidf_add.transform(self._clean_tags(add_txt)))

        X_full = pd.concat([
            X_imp.reset_index(drop=True),
            pd.DataFrame(ing_svd, columns=[f"ing_svd_{i}" for i in range(45)]),
            pd.DataFrame(cat_svd, columns=[f"cat_svd_{i}" for i in range(25)]),
            pd.DataFrame(add_svd, columns=[f"add_svd_{i}" for i in range(15)]),
        ], axis=1)

        X_full = X_full[self.feature_names]
        X_scaled = pd.DataFrame(self.scaler.transform(X_full), columns=self.feature_names)
        return X_full, X_scaled

    def predict(self, raw_df: pd.DataFrame, model_name: str = CHAMPION_MODEL):
        """Predicts NOVA class and probabilities for raw input rows."""
        cfg = self.registry[model_name]

        if cfg.get("sparse_tree_blend", False):
            X_in = self.transform_sparse(raw_df)
            lgb_model = self.get_model(cfg.get("lgb_model", "12. LightGBM (Sparse TF-IDF)"))
            xgb_model = self.get_model(cfg.get("xgb_model", "13. XGBoost (Sparse TF-IDF)"))
            p_lgb = np.asarray(lgb_model.predict_proba(X_in))
            p_xgb = np.asarray(xgb_model.predict_proba(X_in))
            w_lgb = float(cfg.get("lgb_weight", 0.65))
            probs = w_lgb * p_lgb + (1.0 - w_lgb) * p_xgb
            preds = np.argmax(probs, axis=1) + 1
            X_full_df, _ = self.transform(raw_df)  # dense summary for UI trigger badges
            return preds, probs, X_full_df

        model = self.get_model(model_name)

        if cfg.get("sparse_input", False) or model_name in SPARSE_MODELS:
            # Sparse TF-IDF + domain path: use the ColumnTransformer
            X_in = self.transform_sparse(raw_df)
            X_full_df, _ = self.transform(raw_df)  # still return dense for UI display
        else:
            X_full_df, X_scaled = self.transform(raw_df)
            X_in = X_scaled if cfg["scaled_input"] else X_full_df

        preds = np.asarray(model.predict(X_in)).ravel().astype(int) + int(cfg["xgb_label_offset"])
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X_in))
        else:
            probs = np.zeros((len(preds), 4))
            for idx, p in enumerate(preds):
                probs[idx, p - 1] = 1.0
        return preds, probs, X_full_df
