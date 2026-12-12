import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "model_ready_rentals.csv"
OUTPUT_PATH = ROOT / "data" / "final_rentals.csv"

df = pd.read_csv(INPUT_PATH)

print("Initial records:", len(df))

# 1. Remove possible repeated listings
comparison_columns = [
    column for column in df.columns
    if column != "datetime"
]

df = df.sort_values("datetime")

df = df.drop_duplicates(
    subset=comparison_columns,
    keep="last"
).copy()

print("After duplicate removal:", len(df))

# 2. Normalize location
df["location"] = (
    df["address"]
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# 3. Extract explicitly available districts
df["district"] = df["address"].str.extract(
    r"^yerevan\s*›\s*(.+)$",
    expand=False
)

df["district"] = df["district"].fillna("unknown")


# Geographical validation
yerevan_mask = df["address"].str.contains(
    r"yerevan|երևան|երեւան|ереван",
    case=False,
    na=False
)

df = df.loc[yerevan_mask].copy()

print("After geographical validation:", len(df))
# 4. Reset dataset index
df = df.reset_index(drop=True)

# 5. Add dataset modification and licensing notice
df["data_notice"] = (
    "Modified by RentWise Yerevan from Real Estate Data Armenia; "
    "CDLA-Sharing-1.0; see data/DATA_LICENSE.md"
)

# 6. Save final dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\n===== FINAL DATASET =====")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Unique locations:", df["location"].nunique())
print("Median rent:", df["price"].median())

print("\nDistrict distribution:")
print(df["district"].value_counts())

print("\nFinal dataset saved successfully!")
print(OUTPUT_PATH)