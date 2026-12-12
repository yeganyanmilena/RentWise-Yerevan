import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "cleaned_rentals.csv"
OUTPUT_PATH = ROOT / "data" / "model_ready_rentals.csv"

df = pd.read_csv(INPUT_PATH)

print("Initial records:", len(df))

# 1. Standardize categorical features
categorical_columns = [
    "construction_type",
    "balcony",
    "furniture",
    "renovation"
]

for column in categorical_columns:
    df[column] = (
        df[column]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("_", " ", regex=False)
    )

# 2. Preserve ambiguous numerical categories
df["balcony"] = df["balcony"].replace({
    "0": "unknown"
})

df["furniture"] = df["furniture"].replace({
    "0": "unknown",
    "1": "unknown",
    "2": "unknown"
})

# 3. Validate building and apartment floors
df = df[
    (df["floor"] >= 0)
    & (df["floors_in_the_building"] >= 1)
    & (df["floor"] <= df["floors_in_the_building"])
].copy()

# 4. Validate bathroom count and ceiling height
df = df[
    df["number_of_bathrooms"].between(1, 5)
    & df["ceiling_height"].between(2, 5)
].copy()

# 5. Normalize location text
df["address"] = (
    df["address"]
    .fillna("unknown")
    .astype(str)
    .str.strip()
    .str.lower()
)

# 6. Select relevant features
selected_columns = [
    "construction_type",
    "new_construction",
    "elevator",
    "floors_in_the_building",
    "floor_area",
    "number_of_rooms",
    "number_of_bathrooms",
    "ceiling_height",
    "floor",
    "balcony",
    "furniture",
    "renovation",
    "address",
    "datetime",
    "price",
    "price_per_m2"
]

df = df[selected_columns].copy()

# 7. Save prepared dataset
df = df.reset_index(drop=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\n===== FEATURE ENGINEERING RESULTS =====")
print("Final records:", len(df))
print("Total columns:", len(df.columns))

for column in categorical_columns:
    print("\n", column)
    print(df[column].value_counts())

print("\nMissing values:")
print(df.isna().sum())

print("\nPrepared dataset saved successfully!")
print(OUTPUT_PATH)