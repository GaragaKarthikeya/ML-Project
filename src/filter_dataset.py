"""
filter_dataset.py
-----------------
Streams the uncompressed Open Food Facts MongoDB archive, filters for valid 
NOVA groups (1 to 4), enforces physiological data sanity bounds, and extracts
a clean, stratified, model-ready dataset.

Author: Team Nova ML Project
"""

import os
import time
import struct
import json
import csv
import bson

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ARCHIVE = os.path.join(BASE_DIR, "dataset", "raw", "openfoodfacts-mongodbdump", "openfoodfacts-mongodbdump")
DEFAULT_OUT_CSV = os.path.join(BASE_DIR, "dataset", "processed", "nova_cleaned_dataset.csv")
DEFAULT_FINAL_CSV = os.path.join(BASE_DIR, "dataset", "processed", "nova_cleaned_final.csv")
DEFAULT_SUMMARY_JSON = os.path.join(BASE_DIR, "dataset", "processed", "filtering_summary.json")


def clean_float(val, min_val=0.0, max_val=100.0):
    """Safely converts to float and checks physical plausibility bounds."""
    if val is None:
        return None
    try:
        f = float(val)
        if min_val <= f <= max_val:
            return round(f, 3)
        return None
    except (ValueError, TypeError):
        return None

def clean_int(val, min_val=0, max_val=500):
    """Safely converts to non-negative integer."""
    if val is None:
        return None
    try:
        i = int(val)
        if min_val <= i <= max_val:
            return i
        return None
    except (ValueError, TypeError):
        return None

def extract_dataset(
    archive_path=DEFAULT_ARCHIVE,
    output_csv=DEFAULT_OUT_CSV,
    final_csv=DEFAULT_FINAL_CSV,
    summary_json=DEFAULT_SUMMARY_JSON,
    targets=None,
    max_scan=5000000
):
    if targets is None:
        targets = {1: 44000, 2: 16000, 3: 44000, 4: 56000}
    print("=" * 65)
    print("  OPEN FOOD FACTS -> NOVA DATASET FILTERING PIPELINE")
    print("=" * 65)
    print(f"Source Archive : {archive_path}")
    print(f"Target Output  : {output_csv}")
    print(f"Quotas         : {targets}")
    print(f"Max Scan Limit : {max_scan:,} documents\n")

    if not os.path.exists(archive_path):
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    fieldnames = [
        "code",
        "product_name",
        "nova_group",
        "energy_kcal_100g",
        "fat_100g",
        "saturated_fat_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "fiber_100g",
        "proteins_100g",
        "salt_100g",
        "sodium_100g",
        "additives_n",
        "additives_tags",
        "ingredients_n",
        "ingredients_text",
        "categories_tags",
        "countries_tags",
        "nutriscore_grade"
    ]

    t0 = time.time()
    collected = {1: 0, 2: 0, 3: 0, 4: 0}
    seen_codes = set()
    total_scanned = 0
    total_written = 0
    total_target = sum(targets.values())

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    with open(archive_path, "rb") as fin, open(output_csv, "w", newline="", encoding="utf-8") as fout, open(final_csv, "w", newline="", encoding="utf-8") as fout_final:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer_final = csv.DictWriter(fout_final, fieldnames=fieldnames)
        writer_final.writeheader()

        # Skip the MongoDB archive prelude (magic + header + collection metadata)
        magic = fin.read(4)
        if magic != b"\x6d\xe2\x99\x81":
            print(f"Warning: Unexpected magic header: {magic.hex()}")

        # Read prelude BSON
        header_len = struct.unpack("<i", fin.read(4))[0]
        fin.seek(4)
        _ = fin.read(header_len)

        # Read collection metadata BSON
        coll_meta_len = struct.unpack("<i", fin.read(4))[0]
        fin.seek(fin.tell() - 4)
        _ = fin.read(coll_meta_len)

        print(f"Prelude parsed. Streaming documents from byte offset {fin.tell():,}...")

        last_print = time.time()

        while total_scanned < max_scan and sum(collected.values()) < total_target:
            prefix = fin.read(4)
            if len(prefix) < 4:
                print("Reached end of file.")
                break

            val = struct.unpack("<I", prefix)[0]

            # 0xFFFFFFFF denotes a MongoDB multiplexer control block / header
            if val == 0xFFFFFFFF:
                hdr = fin.read(4)
                if len(hdr) < 4:
                    print("Reached end of file.")
                    break
                hlen = struct.unpack("<i", hdr)[0]
                fin.seek(fin.tell() - 4 + hlen)
                continue

            doc_len = val
            if doc_len <= 0 or doc_len > 50 * 1024 * 1024:
                continue

            # Read document payload
            data = prefix + fin.read(doc_len - 4)
            total_scanned += 1

            try:
                doc = bson.BSON(data).decode()
            except Exception:
                continue

            # Filter 1: Valid Target Label (NOVA 1, 2, 3, 4)
            nova = doc.get("nova_group")
            try:
                nova = int(nova)
            except (ValueError, TypeError):
                continue

            if nova not in [1, 2, 3, 4]:
                continue

            # Check if quota for this NOVA group is already full
            if collected[nova] >= targets.get(nova, 0):
                continue

            code = str(doc.get("code", doc.get("_id", ""))).strip()
            if not code or code in seen_codes:
                continue

            # Filter 2: Non-empty product name
            name = doc.get("product_name") or doc.get("product_name_en")
            if not name or not str(name).strip():
                continue
            name = str(name).strip().replace("\n", " ").replace("\r", " ")

            # Filter 3: Nutriments extraction & bounds checking
            nutr = doc.get("nutriments", {})
            kcal = clean_float(nutr.get("energy-kcal_100g", nutr.get("energy-kcal")), 0.0, 1000.0)
            fat = clean_float(nutr.get("fat_100g", nutr.get("fat")), 0.0, 100.0)
            sat_fat = clean_float(nutr.get("saturated-fat_100g", nutr.get("saturated-fat")), 0.0, 100.0)
            carbs = clean_float(nutr.get("carbohydrates_100g", nutr.get("carbohydrates")), 0.0, 100.0)
            sugars = clean_float(nutr.get("sugars_100g", nutr.get("sugars")), 0.0, 100.0)
            fiber = clean_float(nutr.get("fiber_100g", nutr.get("fiber")), 0.0, 100.0)
            proteins = clean_float(nutr.get("proteins_100g", nutr.get("proteins")), 0.0, 100.0)
            salt = clean_float(nutr.get("salt_100g", nutr.get("salt")), 0.0, 100.0)
            sodium = clean_float(nutr.get("sodium_100g", nutr.get("sodium")), 0.0, 40.0)

            # Filter 4: Must have at least 3 core nutritional values + macro consistency
            core_nutrients = [kcal, fat, carbs, sugars, proteins, salt]
            if sum(x is not None for x in core_nutrients) < 3:
                continue
            if sugars is not None and carbs is not None and sugars > carbs + 0.5:
                continue
            if sat_fat is not None and fat is not None and sat_fat > fat + 0.5:
                continue

            # Additives
            additives_n = clean_int(doc.get("additives_n", nutr.get("additives_n")), 0, 100)
            additives_tags = doc.get("additives_tags", [])
            if isinstance(additives_tags, list):
                additives_str = ",".join([str(t) for t in additives_tags if t])
                if additives_n is None:
                    additives_n = len(additives_tags)
            else:
                additives_str = ""

            # Ingredients
            ingredients_n = clean_int(doc.get("ingredients_n"), 0, 500)
            ingredients_text = doc.get("ingredients_text") or doc.get("ingredients_text_en")
            if ingredients_text:
                ingredients_text = str(ingredients_text).strip().replace("\n", " ").replace("\r", " ")[:1500]
            else:
                ingredients_text = ""

            # Categories & Countries
            cat_tags = doc.get("categories_tags", [])
            categories_str = ",".join([str(c) for c in cat_tags if c]) if isinstance(cat_tags, list) else ""

            country_tags = doc.get("countries_tags", [])
            countries_str = ",".join([str(c) for c in country_tags if c]) if isinstance(country_tags, list) else ""

            # Nutriscore grade
            ns_grade = str(doc.get("nutriscore_grade", "")).strip().lower()
            if ns_grade not in ["a", "b", "c", "d", "e"]:
                ns_grade = ""

            row = {
                "code": str(doc.get("code", doc.get("_id", ""))),
                "product_name": name[:150],
                "nova_group": nova,
                "energy_kcal_100g": kcal if kcal is not None else "",
                "fat_100g": fat if fat is not None else "",
                "saturated_fat_100g": sat_fat if sat_fat is not None else "",
                "carbohydrates_100g": carbs if carbs is not None else "",
                "sugars_100g": sugars if sugars is not None else "",
                "fiber_100g": fiber if fiber is not None else "",
                "proteins_100g": proteins if proteins is not None else "",
                "salt_100g": salt if salt is not None else "",
                "sodium_100g": sodium if sodium is not None else "",
                "additives_n": additives_n if additives_n is not None else 0,
                "additives_tags": additives_str,
                "ingredients_n": ingredients_n if ingredients_n is not None else "",
                "ingredients_text": ingredients_text,
                "categories_tags": categories_str[:300],
                "countries_tags": countries_str[:150],
                "nutriscore_grade": ns_grade
            }

            seen_codes.add(code)
            writer.writerow(row)
            writer_final.writerow(row)
            collected[nova] += 1
            total_written += 1

            if time.time() - last_print > 3.0:
                elapsed = time.time() - t0
                speed = total_scanned / elapsed if elapsed > 0 else 0
                print(f"Scanned: {total_scanned:,} | Collected: {total_written:,}/{total_target:,} | "
                      f"NOVA: G1={collected[1]:,}, G2={collected[2]:,}, G3={collected[3]:,}, G4={collected[4]:,} "
                      f"({speed:.0f} docs/sec)")
                last_print = time.time()

    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print("  EXTRACTION COMPLETE!")
    print("=" * 65)
    print(f"Total Documents Scanned : {total_scanned:,}")
    print(f"Total Filtered Saved    : {total_written:,}")
    print(f"NOVA Group 1 (Fresh)    : {collected[1]:,}")
    print(f"NOVA Group 2 (Culinary) : {collected[2]:,}")
    print(f"NOVA Group 3 (Processed): {collected[3]:,}")
    print(f"NOVA Group 4 (Ultra)    : {collected[4]:,}")
    print(f"Output File             : {output_csv}")
    print(f"File Size               : {os.path.getsize(output_csv) / (1024*1024):.2f} MB")
    print(f"Total Time Taken        : {elapsed:.2f} seconds ({total_scanned/elapsed:.0f} docs/sec)\n")

    summary = {
        "source_archive": archive_path,
        "output_csv": output_csv,
        "scanned_documents": total_scanned,
        "total_records_saved": total_written,
        "nova_distribution": collected,
        "time_elapsed_seconds": round(elapsed, 2),
        "fields_extracted": fieldnames
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"Summary saved to: {summary_json}")

if __name__ == "__main__":
    extract_dataset()

