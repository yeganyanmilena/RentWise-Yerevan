import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "apartments_for_rent.csv"
OUTPUT_PATH = ROOT / "data" / "cleaned_rentals.csv"

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Original records:", len(df))

# 1. Remove duplicate records
df = df.drop_duplicates()
print("After removing duplicates:", len(df))

# 2. Keep only Yerevan listings
df = df[df["reg_id"] == 1].copy()
print("Yerevan listings:", len(df))

# 3. Keep only monthly rentals
df = df[df["duration"] == "monthly"].copy()
print("Monthly rentals:", len(df))

# 4. Keep prices in Armenian drams
df = df[df["currency"] == "AMD"].copy()
print("AMD listings:", len(df))

# 5. Convert numerical columns
numeric_columns = [
    "price",
    "floor_area",
    "number_of_rooms",
    "floor",
    "floors_in_the_building"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# 6. Remove missing essential values
df = df.dropna(
    subset=["price", "floor_area", "number_of_rooms"]
)

# 7. Filter implausible values
df = df[
    df["price"].between(30000, 5000000)
    & df["floor_area"].between(10, 500)
    & df["number_of_rooms"].between(1, 10)
].copy()

# 8. Convert dates
df["datetime"] = pd.to_datetime(
    df["datetime"], errors="coerce"
)

# 9. Calculate price per square meter
df["price_per_m2"] = df["price"] / df["floor_area"]

# 10. Save cleaned dataset
df = df.reset_index(drop=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\n===== CLEANING RESULTS =====")
print("Final records:", len(df))
print("Average rent:", round(df["price"].mean(), 2))
print("Median rent:", df["price"].median())
print("Minimum rent:", df["price"].min())
print("Maximum rent:", df["price"].max())
print("\nCleaned dataset saved successfully!")
print(OUTPUT_PATH)