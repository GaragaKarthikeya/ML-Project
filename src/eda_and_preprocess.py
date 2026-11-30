"""
eda_and_preprocess.py
---------------------
Step 3 (Unified Pipeline):
1. Loads the cleaned, macro-consistent dataset (nova_cleaned_final.csv, excluding
   the downstream nutriscore_grade proxy).
2. Exploratory Data Analysis (EDA) & 4 high-resolution plots in outputs/figures/eda/.
3. Group-Aware 80/20 Split (StratifiedGroupKFold) preventing identical product names
   or long ingredient lists from leaking across train and test.
4. Zero-Leakage Median Imputation + Missingness Indicators + Nutrition Ratios.
5. Pure Unsupervised TF-IDF + TruncatedSVD on ingredients_text (45), categories_tags (25),
   and additives_tags (15), plus interpretable UPF keyword flags.
"""

import os
import re
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({'font.size': 11, 'figure.autolayout': True})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "processed", "nova_cleaned_final.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "processed")
PREPROC_DIR = os.path.join(BASE_DIR, "models", "preprocessors")
EDA_DIR = os.path.join(BASE_DIR, "outputs", "figures", "eda")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PREPROC_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

print("=" * 74)
print("  STEP 3: CLEANED DATA EDA & GROUP-AWARE MULTIMODAL PREPROCESSING")
print("=" * 74)

# 1. Load Cleaned Dataset
df = pd.read_csv(DATASET_PATH, dtype={"code": str})
print(f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
print("Class counts:\n", df['nova_group'].value_counts().sort_index(), "\n")

# 2. Generate EDA Plots
colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']

plt.figure(figsize=(8, 5))
counts = df['nova_group'].value_counts().sort_index()
bars = plt.bar([f"NOVA {k}" for k in counts.index], counts.values, color=colors, edgecolor='black', alpha=0.85)
label_offset = max(counts.values) * 0.015
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + label_offset, f"{int(yval):,} ({yval/len(df)*100:.1f}%)", ha='center', va='bottom', fontweight='bold')
plt.title(f"Class Distribution across NOVA Groups ({len(df):,} Cleaned Products)", fontsize=13, fontweight='bold', pad=15)
plt.xlabel("NOVA Group", fontweight='bold')
plt.ylabel("Number of Food Products", fontweight='bold')
plt.ylim(0, max(counts.values) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "1_nova_distribution.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
missing = missing[missing > 0]
if len(missing) > 0:
    sns.barplot(x=missing.values, y=missing.index, hue=missing.index, palette="mako", legend=False)
    for i, v in enumerate(missing.values):
        plt.text(v + 0.5, i, f"{v:.1f}%", va='center', fontweight='bold')
    plt.xlim(0, max(missing.values) * 1.15)
plt.title("Missing Value Rate per Column (%)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Missing Percentage (%)", fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "2_missing_values.png"), dpi=300)
plt.close()

nutritional_cols = [
    'energy_kcal_100g', 'fat_100g', 'saturated_fat_100g',
    'carbohydrates_100g', 'sugars_100g', 'fiber_100g',
    'proteins_100g', 'salt_100g', 'sodium_100g', 'additives_n'
]
plt.figure(figsize=(10, 8))
corr = df[nutritional_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, square=True, linewidths=0.5)
plt.title("Correlation Matrix of Nutritional Features", fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "3_correlation_matrix.png"), dpi=300)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
nutrients_to_plot = [
    ('sugars_100g', 'Sugars per 100g (g)'),
    ('saturated_fat_100g', 'Saturated Fat per 100g (g)'),
    ('additives_n', 'Additives Count'),
    ('energy_kcal_100g', 'Energy (kcal/100g)')
]
for idx, (col, label) in enumerate(nutrients_to_plot):
    ax = axes[idx // 2, idx % 2]
    sns.boxplot(x='nova_group', y=col, data=df, ax=ax, hue='nova_group', palette=colors, legend=False, showfliers=False)
    ax.set_title(f"{label} by NOVA Group", fontweight='bold')
    ax.set_xlabel("NOVA Group", fontweight='bold')
    ax.set_ylabel(label, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "4_nutrients_by_nova.png"), dpi=300)
plt.close()
print(" -> Saved 4 EDA plots to outputs/figures/eda/")

# 3. Group-Aware 80/20 Split (Preventing duplicate/variant product leakage)
def norm_txt(s):
    return re.sub(r'[^a-z0-9]+', ' ', str(s or '').lower()).strip()

n = len(df)
parent = list(range(n))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

seen = {}
for idx, (pname, ing) in enumerate(zip(df['product_name'], df['ingredients_text'])):
    nm = norm_txt(pname)
    if nm:
        k = ('n', nm)
        if k in seen: union(idx, seen[k])
        else: seen[k] = idx
    ig = norm_txt(ing)
    if len(ig) >= 40 and len(ig.split()) >= 6:
        k = ('i', ig)
        if k in seen: union(idx, seen[k])
        else: seen[k] = idx

groups = np.array([find(i) for i in range(n)], dtype=np.int32)
y = df['nova_group'].astype(int)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(sgkf.split(np.zeros(n), y, groups))
train_idx, test_idx = folds[0]

assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "Group leakage detected!"

X_train_raw = df.iloc[train_idx].copy()
X_test_raw = df.iloc[test_idx].copy()
y_train = y.iloc[train_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)
groups_train = groups[train_idx]

print(f"Group-Aware 80/20 Split: Train={len(X_train_raw):,} | Test={len(X_test_raw):,} (0 shared product groups!)\n")

# 4. Interpretable Feature Engineering (Package Info Only — excludes Nutri-Score proxy)
def build_structured_features(sub_df):
    out = pd.DataFrame(index=sub_df.index)

    raw_nums = [
        'energy_kcal_100g', 'fat_100g', 'saturated_fat_100g',
        'carbohydrates_100g', 'sugars_100g', 'fiber_100g',
        'proteins_100g', 'salt_100g', 'sodium_100g',
        'additives_n', 'ingredients_n'
    ]
    for col in raw_nums:
        out[col] = pd.to_numeric(sub_df[col], errors='coerce')

    # Missingness indicators BEFORE imputation
    for col in ['energy_kcal_100g', 'fat_100g', 'saturated_fat_100g',
                'carbohydrates_100g', 'sugars_100g', 'fiber_100g',
                'proteins_100g', 'salt_100g', 'ingredients_n']:
        out[f'miss_{col}'] = out[col].isna().astype(int)

    ing_txt = sub_df['ingredients_text'].fillna("").astype(str).str.lower()
    add_txt = sub_df['additives_tags'].fillna("").astype(str).str.lower()
    cat_txt = sub_df['categories_tags'].fillna("").astype(str).str.lower()
    cnt_txt = sub_df['countries_tags'].fillna("").astype(str).str.lower()

    out['ing_char_len'] = ing_txt.str.len()
    out['ing_comma_count'] = np.where(ing_txt == "", 0, ing_txt.str.count(',') + 1)

    # Interpretable UPF keyword flags
    out['has_flavoring'] = ing_txt.str.contains(r'flavo[u]?r|ar[oô]m[ae]|essence|vanillin', regex=True).astype(int)
    out['has_sweetener_syrup'] = ing_txt.str.contains(
        r'syrup|sirop|fructose|glucose|dextrose|maltodextrin|sucralose|aspartame|acesulfame|stevia|sorbitol|xylitol|invert sugar|corn starch',
        regex=True
    ).astype(int)
    out['has_emulsifier_gum'] = ing_txt.str.contains(
        r'lecithin|l[eé]cithine|emulsifier|[eé]mulsifiant|stabilizer|stabilisant|xanthan|guar|carrageenan|pectin|diglyceride|polysorbate|modified.*starch|amidon modifi',
        regex=True
    ).astype(int)
    out['has_preservative_color'] = ing_txt.str.contains(
        r'preservative|conservateur|benzoate|sorbate|nitrite|sulfite|colou?r|colorant|caramel|annatto|citric acid|acide citrique|ascorbic',
        regex=True
    ).astype(int)
    out['has_refined_oil'] = ing_txt.str.contains(
        r'palm oil|huile de palme|hydrogenated|hydrog[eé]n|shortening|margarine|rapeseed|soybean oil|sunflower oil',
        regex=True
    ).astype(int)
    out['has_protein_isolate'] = ing_txt.str.contains(
        r'isolate|isolat|hydrolyzed|hydrolys|whey|casein|yeast extract|extrait de levure|soy protein|milk powder|skimmed milk',
        regex=True
    ).astype(int)

    out['has_cosmetic_additive'] = add_txt.str.contains(r'e1\d\d|e322|e4\d\d|e5\d\d|e6\d\d|e95\d', regex=True).astype(int)
    out['is_us_market'] = cnt_txt.str.contains('united-states', regex=False).astype(int)
    out['is_fr_market'] = cnt_txt.str.contains('france', regex=False).astype(int)
    out['cat_count'] = np.where(cat_txt.isin(['', 'en:null']), 0, cat_txt.str.count(',') + 1)

    return out

print("Building structured nutrition, additive & UPF keyword features...")
X_train_num = build_structured_features(X_train_raw)
X_test_num = build_structured_features(X_test_raw)

num_cols = list(X_train_num.columns)
imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train_num), columns=num_cols, index=X_train_num.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test_num), columns=num_cols, index=X_test_num.index)

# Nutritional ratios
for d in [X_train_imp, X_test_imp]:
    d['sugar_to_carb_ratio'] = (d['sugars_100g'] / (d['carbohydrates_100g'] + 1e-5)).clip(0, 1)
    d['sat_fat_to_fat_ratio'] = (d['saturated_fat_100g'] / (d['fat_100g'] + 1e-5)).clip(0, 1)
    d['fiber_to_carb_ratio'] = (d['fiber_100g'] / (d['carbohydrates_100g'] + 1e-5)).clip(0, 1)
    d['protein_to_energy_ratio'] = (d['proteins_100g'] * 4.0 / (d['energy_kcal_100g'] + 1.0)).clip(0, 1)
    computed_kcal = (d['carbohydrates_100g'] * 4.0) + (d['proteins_100g'] * 4.0) + (d['fat_100g'] * 9.0)
    d['macro_cal_diff'] = (d['energy_kcal_100g'] - computed_kcal).clip(-200, 200)
    d['has_additives'] = (d['additives_n'] > 0).astype(int)
    d['is_high_sugar'] = (d['sugars_100g'] > 15.0).astype(int)
    d['is_high_sodium'] = (d['sodium_100g'] > 0.6).astype(int)

# 5. Pure Unsupervised NLP Features via TF-IDF + TruncatedSVD
print("Extracting unsupervised TF-IDF + SVD topics (Ingredients=45, Categories=25, Additives=15)...")

def clean_tags_str(series):
    return series.fillna("").astype(str).str.lower().str.replace("en:", "", regex=False).str.replace(",", " ", regex=False)

# A) Ingredients text -> 45 SVD topics
tfidf_ing = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=4, sublinear_tf=True)
svd_ing = TruncatedSVD(n_components=45, random_state=42)
ing_train_svd = svd_ing.fit_transform(tfidf_ing.fit_transform(X_train_raw['ingredients_text'].fillna("").astype(str).str.lower()))
ing_test_svd = svd_ing.transform(tfidf_ing.transform(X_test_raw['ingredients_text'].fillna("").astype(str).str.lower()))
ing_svd_cols = [f"ing_svd_{i}" for i in range(45)]

# B) Categories tags -> 25 SVD topics
tfidf_cat = TfidfVectorizer(max_features=3000, min_df=4, sublinear_tf=True)
svd_cat = TruncatedSVD(n_components=25, random_state=42)
cat_train_svd = svd_cat.fit_transform(tfidf_cat.fit_transform(clean_tags_str(X_train_raw['categories_tags'])))
cat_test_svd = svd_cat.transform(tfidf_cat.transform(clean_tags_str(X_test_raw['categories_tags'])))
cat_svd_cols = [f"cat_svd_{i}" for i in range(25)]

# C) Additives E-number tags -> 15 SVD topics
tfidf_add = TfidfVectorizer(max_features=500, min_df=3, token_pattern=r'(?u)\b\w+\b', binary=True)
svd_add = TruncatedSVD(n_components=15, random_state=42)
add_train_svd = svd_add.fit_transform(tfidf_add.fit_transform(clean_tags_str(X_train_raw['additives_tags'])))
add_test_svd = svd_add.transform(tfidf_add.transform(clean_tags_str(X_test_raw['additives_tags'])))
add_svd_cols = [f"add_svd_{i}" for i in range(15)]

print(f" -> Ingredients TF-IDF: {len(tfidf_ing.vocabulary_):,} | 45 SVD var: {svd_ing.explained_variance_ratio_.sum()*100:.2f}%")
print(f" -> Categories  TF-IDF: {len(tfidf_cat.vocabulary_):,} | 25 SVD var: {svd_cat.explained_variance_ratio_.sum()*100:.2f}%")
print(f" -> Additives   TF-IDF: {len(tfidf_add.vocabulary_):,} | 15 SVD var: {svd_add.explained_variance_ratio_.sum()*100:.2f}%")

# Merge all features
X_train_full = pd.concat([
    X_train_imp.reset_index(drop=True),
    pd.DataFrame(ing_train_svd, columns=ing_svd_cols),
    pd.DataFrame(cat_train_svd, columns=cat_svd_cols),
    pd.DataFrame(add_train_svd, columns=add_svd_cols),
], axis=1)

X_test_full = pd.concat([
    X_test_imp.reset_index(drop=True),
    pd.DataFrame(ing_test_svd, columns=ing_svd_cols),
    pd.DataFrame(cat_test_svd, columns=cat_svd_cols),
    pd.DataFrame(add_test_svd, columns=add_svd_cols),
], axis=1)

final_feature_names = list(X_train_full.columns)
print(f" -> Total Uniform Clean Features: {len(final_feature_names)}\n")

# 6. Feature Scaling
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_full), columns=final_feature_names)
X_test_scaled = pd.DataFrame(scaler.transform(X_test_full), columns=final_feature_names)

# 7. Save Processed Data & Artifacts
X_train_full.to_csv(os.path.join(OUTPUT_DIR, "X_train.csv"), index=False)
X_test_full.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
X_train_scaled.to_csv(os.path.join(OUTPUT_DIR, "X_train_scaled.csv"), index=False)
X_test_scaled.to_csv(os.path.join(OUTPUT_DIR, "X_test_scaled.csv"), index=False)
y_train.to_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)
np.save(os.path.join(OUTPUT_DIR, "groups_train.npy"), groups_train)

# Save split raw product metadata for Error Analysis & UI sample browsing
X_test_raw[['code', 'product_name', 'ingredients_text', 'categories_tags', 'additives_tags']].assign(nova_group=y_test.values).to_csv(
    os.path.join(OUTPUT_DIR, "test_metadata.csv"), index=False
)

joblib.dump(imputer, os.path.join(PREPROC_DIR, "imputer.joblib"))
joblib.dump(scaler, os.path.join(PREPROC_DIR, "scaler.joblib"))
joblib.dump(tfidf_ing, os.path.join(PREPROC_DIR, "tfidf_ing.joblib"))
joblib.dump(svd_ing, os.path.join(PREPROC_DIR, "svd_ing.joblib"))
joblib.dump(tfidf_cat, os.path.join(PREPROC_DIR, "tfidf_cat.joblib"))
joblib.dump(svd_cat, os.path.join(PREPROC_DIR, "svd_cat.joblib"))
joblib.dump(tfidf_add, os.path.join(PREPROC_DIR, "tfidf_add.joblib"))
joblib.dump(svd_add, os.path.join(PREPROC_DIR, "svd_add.joblib"))

nutrition_cols = [
    'energy_kcal_100g', 'fat_100g', 'saturated_fat_100g', 'carbohydrates_100g',
    'sugars_100g', 'fiber_100g', 'proteins_100g', 'salt_100g', 'sodium_100g',
    'miss_energy_kcal_100g', 'miss_fat_100g', 'miss_saturated_fat_100g',
    'miss_carbohydrates_100g', 'miss_sugars_100g', 'miss_fiber_100g',
    'miss_proteins_100g', 'miss_salt_100g',
    'sugar_to_carb_ratio', 'sat_fat_to_fat_ratio', 'fiber_to_carb_ratio',
    'protein_to_energy_ratio', 'macro_cal_diff', 'is_high_sugar', 'is_high_sodium'
]
additives_cols = ['additives_n', 'has_additives', 'has_cosmetic_additive'] + add_svd_cols
ingredients_cols = [
    'ingredients_n', 'miss_ingredients_n', 'ing_char_len', 'ing_comma_count',
    'has_flavoring', 'has_sweetener_syrup', 'has_emulsifier_gum',
    'has_preservative_color', 'has_refined_oil', 'has_protein_isolate'
] + ing_svd_cols
category_meta_cols = ['is_us_market', 'is_fr_market', 'cat_count'] + cat_svd_cols

meta = {
    "source_csv": DATASET_PATH,
    "total_samples": len(df),
    "train_samples": len(X_train_full),
    "test_samples": len(X_test_full),
    "features_count": len(final_feature_names),
    "feature_names": final_feature_names,
    "feature_groups": {
        "nutrition": nutrition_cols,
        "additives": additives_cols,
        "ingredients": ingredients_cols,
        "categories_and_meta": category_meta_cols
    },
    "imputation_strategy": "median",
    "split_method": "StratifiedGroupKFold(n_splits=5) — zero product group overlap",
    "random_state": 42
}
with open(os.path.join(OUTPUT_DIR, "preprocessing_metadata.json"), "w") as f:
    json.dump(meta, f, indent=4)

print("=" * 74)
print(f"  STEP 3 COMPLETE: {len(df):,} GROUP-AWARE FEATURES SAVED!")
print("=" * 74)
print(f"Train shape : {X_train_full.shape} | Test shape: {X_test_full.shape}")
print(f"Feature groups -> Nutrition: {len(nutrition_cols)}, Additives: {len(additives_cols)}, "
      f"Ingredients: {len(ingredients_cols)}, Categories/Meta: {len(category_meta_cols)}")
