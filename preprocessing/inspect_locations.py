import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "model_ready_rentals.csv"
)

print("===== LOCATION ANALYSIS =====")

print("Unique addresses:", df["address"].nunique())

print("\nMost frequent addresses:")
print(df["address"].value_counts().head(40))

print("\nExplicit district addresses:")

district_mask = df["address"].str.contains(
    "›", regex=False, na=False
)

print(df.loc[district_mask, "address"].value_counts())

print("\nExplicit district records:", district_mask.sum())

print("\n===== POSSIBLE REPEATED LISTINGS =====")

comparison_columns = [
    column for column in df.columns
    if column != "datetime"
]

print(
    "Matching records excluding collection date:",
    df.duplicated(subset=comparison_columns).sum()
)

print("\n===== PRICE DISTRIBUTION =====")

print(df["price"].quantile([
    0, 0.01, 0.05, 0.25,
    0.50, 0.75, 0.95, 0.99, 1
]))