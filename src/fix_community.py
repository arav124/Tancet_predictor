# fix_add_community.py
import os
import pandas as pd
import numpy as np
import pickle

BASE = "D:/Projects/Tancet/Tancet_predictor/"
FEATURES_CSV = os.path.join(BASE, "data/processed/features.csv")
LE_COMM_PATH = os.path.join(BASE, "models/le_community.pkl")
OUT_CSV = FEATURES_CSV  # overwrite (or change to new file if you prefer)

print("Loading:", FEATURES_CSV)
df = pd.read_csv(FEATURES_CSV)

print("Columns present:", df.columns.tolist())

if "community" in df.columns:
    print("community column already present — nothing to do.")
else:
    # Try to detect possible encoded community column names
    candidates = [c for c in df.columns if "comm" in c.lower() or "allotted" in c.lower()]
    print("Possible encoded columns candidates:", candidates)

    # preferred candidate names in order
    preferred = ["community_enc", "allotted_category_encoded", "allotted_category", "allotted_community", "commu_nity", "commun_ity"]
    candidate_col = None
    for p in preferred:
        if p in df.columns:
            candidate_col = p
            break

    if candidate_col is None and candidates:
        candidate_col = candidates[0]

    if candidate_col is None:
        raise SystemExit("No candidate encoded-community column found in features.csv. Please provide the encoded community column or the original dataset with 'community' column.")

    print("Chosen candidate column to decode as community:", candidate_col)

    # Attempt to load LabelEncoder
    if os.path.exists(LE_COMM_PATH):
        print("Loading LabelEncoder from:", LE_COMM_PATH)
        le = pickle.load(open(LE_COMM_PATH, "rb"))
        # build index->class mapping as a safe fallback
        idx_to_class = {i: c for i, c in enumerate(le.classes_)}

        # Prepare encoded values (coerce to int where possible)
        enc_vals = df[candidate_col].replace({np.nan: None}).values

        # Try direct inverse_transform (safe)
        try:
            # LabelEncoder expects 1D array of labels that are in le.classes_
            # If candidate_col already contains the original string classes (rare), this will fail and we'll skip
            enc_numeric = np.array(enc_vals, dtype=int)
            decoded = le.inverse_transform(enc_numeric)
            df["community"] = decoded
            print("Decoded community using le.inverse_transform (numeric encoded values).")
        except Exception as e:
            print("Direct inverse_transform failed:", str(e))
            # Try mapping via indices -> classes (works if enc_vals are integer indices)
            try:
                enc_numeric = []
                for v in enc_vals:
                    if pd.isna(v):
                        enc_numeric.append(None)
                    else:
                        try:
                            enc_numeric.append(int(v))
                        except:
                            enc_numeric.append(None)
                # map integers to classes; if None, set NaN
                decoded = [idx_to_class.get(int(x)) if (x is not None and int(x) in idx_to_class) else None for x in enc_numeric]
                df["community"] = decoded
                print("Decoded community using manual idx->class mapping.")
            except Exception as e2:
                print("Fallback mapping also failed:", e2)
                raise SystemExit("Unable to decode community from encoded column with available encoder. Inspect your encoded values and the saved le_community.pkl.")
    else:
        # No label encoder file present — try to guess mapping if candidate contains human-readable values
        print("LabelEncoder file not found at:", LE_COMM_PATH)
        print("Attempting best-effort guess: if candidate_col already contains community text, copy it to 'community'.")
        # If values look like strings like 'BC', 'MBC' then just copy
        sample_vals = df[candidate_col].dropna().astype(str).unique()[:20]
        print("Sample values from candidate column:", sample_vals)
        if all(len(str(x)) <= 5 and str(x).isalpha() or " " in str(x) or "-" in str(x) for x in sample_vals):
            df["community"] = df[candidate_col].astype(str).str.strip().str.upper()
            print("Copied candidate column into 'community' (after uppercase/strip).")
        else:
            raise SystemExit("Cannot reconstruct 'community' column automatically and no LabelEncoder present. Please provide le_community.pkl or the original dataset with community column.")

    # Final cleaning
    df["community"] = df["community"].astype("string").str.strip().str.upper().replace({"NAN": pd.NA})
    # Save (overwrite or save as new file)
    df.to_csv(OUT_CSV, index=False)
    print("Saved updated features file with community column to:", OUT_CSV)
    print("Preview unique community values:", df["community"].dropna().unique().tolist())
