import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

print("===== RENTWISE YEREVAN =====")
print("EXPLORATORY DATA ANALYSIS")

# 1. General statistics
print("\n===== GENERAL STATISTICS =====")

print("Total apartments:", len(df))
print("Mean rent:", round(df["price"].mean(), 2))
print("Median rent:", df["price"].median())
print("Standard deviation:", round(df["price"].std(), 2))
print("Average area:", round(df["floor_area"].mean(), 2))
print("Median price per m2:", round(df["price_per_m2"].median(), 2))

# 2. Rental price by number of rooms
print("\n===== RENT BY NUMBER OF ROOMS =====")

print(
    df.groupby("number_of_rooms")["price"]
    .agg(["count", "mean", "median"])
    .round(2)
)

# 3. Rental price by renovation
print("\n===== RENT BY RENOVATION =====")

print(
    df.groupby("renovation")["price"]
    .agg(["count", "mean", "median"])
    .sort_values("median", ascending=False)
    .round(2)
)

# 4. Rental price by construction type
print("\n===== RENT BY CONSTRUCTION TYPE =====")

print(
    df.groupby("construction_type")["price"]
    .agg(["count", "mean", "median"])
    .round(2)
)

# 5. Rental price by known district
print("\n===== RENT BY DISTRICT =====")

known_districts = df[df["district"] != "unknown"]

print(
    known_districts.groupby("district")["price"]
    .agg(["count", "mean", "median"])
    .sort_values("median", ascending=False)
    .round(2)
)

# 6. Correlation analysis
print("\n===== CORRELATION WITH RENTAL PRICE =====")

numeric_features = [
    "floor_area",
    "number_of_rooms",
    "number_of_bathrooms",
    "floor",
    "floors_in_the_building",
    "ceiling_height",
    "new_construction",
    "elevator",
    "price"
]

correlations = df[numeric_features].corr()

print(
    correlations["price"]
    .drop("price")
    .sort_values(ascending=False)
    .round(4)
)

print("\nStatistical analysis completed!")