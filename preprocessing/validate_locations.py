import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

mask = df["address"].str.contains(
    r"yerevan|երևան|երեւան|ереван",
    case=False,
    na=False
)

print("===== GEOGRAPHICAL VALIDATION =====")

print("Total records:", len(df))
print("Confirmed Yerevan addresses:", mask.sum())
print("Unverified addresses:", (~mask).sum())

print("\nUnverified address examples:")
print(df.loc[~mask, "address"].value_counts().head(40))