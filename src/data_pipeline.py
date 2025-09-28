import pandas as pd
import glob
import os

RAW_PATH = "data/raw/"
PROCESSED_PATH = "data/processed/allotments_raw.csv"

def load_and_clean():
    all_files = glob.glob(os.path.join(RAW_PATH, "*.xlsx"))
    dfs = []

    for file in all_files:
        year = os.path.basename(file).split("_")[0]  # assumes file name like 2025_allotments.xlsx
        df = pd.read_excel(file)

        # Standardize column names (lowercase, replace spaces with underscores)
        df.columns = (
            df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")
        )

        # Add year column
        df["year"] = year

        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    # Drop exact duplicates
    full_df = full_df.drop_duplicates()

    # Save combined CSV
    os.makedirs("data/processed", exist_ok=True)
    full_df.to_csv(PROCESSED_PATH, index=False)
    print(f"✅ Saved processed data to {PROCESSED_PATH} with {len(full_df)} rows.")

if __name__ == "__main__":
    load_and_clean()
