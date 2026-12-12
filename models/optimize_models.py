import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

# 1. Define features

numerical_features = [
    "floor_area",
    "number_of_rooms",
    "number_of_bathrooms",
    "floor",
    "floors_in_the_building",
    "ceiling_height",
    "new_construction",
    "elevator"
]

categorical_features = [
    "construction_type",
    "balcony",
    "furniture",
    "renovation",
    "location"
]

features = numerical_features + categorical_features

X = df[features]
y = df["price"]

# 2. Group potentially repeated apartments

groups = pd.util.hash_pandas_object(
    df[[
        "location",
        "floor_area",
        "number_of_rooms",
        "floor",
        "floors_in_the_building"
    ]],
    index=False
)

# 3. Reproduce the original split

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]
groups_train = groups.iloc[train_idx]

# 4. Define preprocessing

preprocessor = ColumnTransformer([
    (
        "numerical",
        StandardScaler(),
        numerical_features
    ),
    (
        "categorical",
        OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10
        ),
        categorical_features
    )
])

# 5. Define candidate models

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(
        alpha=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

# 6. Configure cross-validation

cv = GroupKFold(n_splits=5)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

results = []

# 7. Evaluate candidate models

for name, model in models.items():

    print("\nEvaluating:", name, flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    mae = -scores["test_MAE"].mean()
    rmse = -scores["test_RMSE"].mean()
    r2 = scores["test_R2"].mean()
    mae_std = scores["test_MAE"].std()

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAE_STD": mae_std
    })

    print(f"Average MAE: {mae:,.2f} AMD")
    print(f"Average RMSE: {rmse:,.2f} AMD")
    print(f"Average R2: {r2:.4f}")
    print(f"MAE standard deviation: {mae_std:,.2f}")

# 8. Compare models

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\n===== CROSS-VALIDATION RESULTS =====")
print(results_df.to_string(index=False))

print("\nBest candidate:")
print(results_df.iloc[0]["Model"])

# 9. Save evaluation results

output = ROOT / "docs" / "model_comparison.csv"

results_df.to_csv(output, index=False)

print("\nResults saved to:", output)
print("Model comparison completed!")