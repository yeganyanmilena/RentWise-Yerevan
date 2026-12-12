import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

OUTPUT = ROOT / "docs" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

PRIMARY = "#2563EB"
SECONDARY = "#0F766E"

def amd_format(value, position):
    return f"{value / 1000:,.0f}k"

def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print("Created:", filename)


# 1. Rental price distribution

fig, ax = plt.subplots(figsize=(10, 6))

sns.histplot(
    data=df[df["price"] <= df["price"].quantile(0.99)],
    x="price",
    bins=40,
    color=PRIMARY,
    ax=ax
)

ax.axvline(
    df["price"].median(),
    color="#DC2626",
    linestyle="--",
    label="Median: 350,000 AMD"
)

ax.set_title("Distribution of Monthly Rental Prices")
ax.set_xlabel("Monthly rent (AMD)")
ax.set_ylabel("Number of listings")
ax.xaxis.set_major_formatter(FuncFormatter(amd_format))
ax.legend()

save_chart(fig, "01_price_distribution.png")


# 2. Apartment size and rental price

fig, ax = plt.subplots(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="floor_area",
    y="price",
    alpha=0.25,
    color=PRIMARY,
    s=18,
    ax=ax
)

ax.set_title("Apartment Size vs. Monthly Rental Price")
ax.set_xlabel("Apartment size (m²)")
ax.set_ylabel("Monthly rent (AMD)")
ax.yaxis.set_major_formatter(FuncFormatter(amd_format))

save_chart(fig, "02_area_vs_price.png")


# 3. Rental price by number of rooms

fig, ax = plt.subplots(figsize=(10, 6))

rooms = df[df["number_of_rooms"].between(1, 5)]

sns.boxplot(
    data=rooms,
    x="number_of_rooms",
    y="price",
    color=PRIMARY,
    showfliers=False,
    ax=ax
)

ax.set_title("Rental Price by Number of Rooms")
ax.set_xlabel("Number of rooms")
ax.set_ylabel("Monthly rent (AMD)")
ax.yaxis.set_major_formatter(FuncFormatter(amd_format))

save_chart(fig, "03_price_by_rooms.png")


# 4. Rental price by renovation

renovation = (
    df.groupby("renovation")["price"]
    .median()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(10, 6))

renovation.plot(
    kind="barh",
    color=PRIMARY,
    ax=ax
)

ax.set_title("Median Rental Price by Renovation")
ax.set_xlabel("Median monthly rent (AMD)")
ax.set_ylabel("Renovation condition")
ax.xaxis.set_major_formatter(FuncFormatter(amd_format))

save_chart(fig, "04_price_by_renovation.png")


# 5. Rental price by known district

districts = (
    df[df["district"] != "unknown"]
    .groupby("district")["price"]
    .agg(["count", "median"])
)

districts = districts[
    districts["count"] >= 30
].sort_values("median")

fig, ax = plt.subplots(figsize=(10, 6))

districts["median"].plot(
    kind="barh",
    color=SECONDARY,
    ax=ax
)

ax.set_title("Median Rental Price by Known District")
ax.set_xlabel("Median monthly rent (AMD)")
ax.set_ylabel("District")
ax.xaxis.set_major_formatter(FuncFormatter(amd_format))

save_chart(fig, "05_price_by_district.png")


# 6. Correlation heatmap

features = [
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

correlation = df[features].corr()

fig, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    ax=ax
)

ax.set_title("Correlation Matrix of Numerical Features")

save_chart(fig, "06_correlation_heatmap.png")

print("\nAll six visualizations created successfully!")
print("Output folder:", OUTPUT)