import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "cleaned_rentals.csv")

print("\n===== AVAILABLE FEATURES =====")
print(df.columns.tolist())

print("\n===== ADDRESS EXAMPLES =====")
print(df["address"].value_counts().head(30))

print("\n===== MISSING VALUES (%) =====")
print((df.isna().mean() * 100).round(2))

print("\n===== NUMERICAL STATISTICS =====")
print(df.describe().T)

print("\n===== CATEGORICAL FEATURES =====")

for column in df.select_dtypes(include="object").columns:
    if df[column].nunique() <= 30:
        print("\n", column)
        print(df[column].value_counts(dropna=False))