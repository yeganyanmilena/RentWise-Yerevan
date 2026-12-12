import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

df["original_location"] = df["location"]
df["location"] = df["district"].fillna("unknown")

model = joblib.load(
    ROOT / "models" / "deployment_model.joblib"
)

# 1. Retrieve model features

features = list(model.feature_names_in_)

X = df[features]
y = df["price"]

# 2. Reproduce grouped dataset split

groups = pd.util.hash_pandas_object(
    df[[
        "original_location",
        "floor_area",
        "number_of_rooms",
        "floor",
        "floors_in_the_building"
    ]],
    index=False
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

# 3. Calculate permutation importance

print("Calculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=10,
    random_state=42,
    n_jobs=1
)

# 4. Create results table

results = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean,
    "Standard_Deviation": importance.importances_std
})

results = results.sort_values(
    "Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(results.to_string(index=False))

results.to_csv(
    ROOT / "docs" / "deployment_feature_importance.csv",
    index=False
)

# 5. Generate visualization

plot_data = results.sort_values("Importance")

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    plot_data["Feature"]
    .str.replace("_", " ")
    .str.title(),
    plot_data["Importance"],
    xerr=plot_data["Standard_Deviation"],
    color="#2563EB",
    capsize=3
)

ax.axvline(0, color="black", linewidth=0.8)

ax.set_title(
    "Feature Importance - Ridge Regression"
)

ax.set_xlabel(
    "Increase in MAE after permutation (AMD)"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    ROOT / "docs" / "figures" /
    "08_deployment_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFeature importance analysis completed!")