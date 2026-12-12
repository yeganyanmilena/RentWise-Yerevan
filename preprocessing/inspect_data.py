import pandas as pd
from pathlib import Path

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "apartments_for_rent.csv"
)

df = pd.read_csv(DATA_PATH, low_memory=False)

print("\n===== DATASET OVERVIEW =====")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== CURRENCIES =====")
print(df["currency"].value_counts())

print("\n===== RENTAL DURATION =====")
print(df["duration"].value_counts())

print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

print("\n===== DATE RANGE =====")

dates = pd.to_datetime(df["datetime"], errors="coerce")

print("Earliest date:", dates.min())
print("Latest date:", dates.max())
print("Missing or invalid dates:", dates.isna().sum())

print("\n===== ADDRESS EXAMPLES =====")
print(df["address"].value_counts().head(30))

print("\n===== REGION IDs =====")
print(df["reg_id"].value_counts())

print("\n===== PRICE STATISTICS =====")
print(df.groupby("currency")["price"].describe())