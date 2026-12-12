import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

# 1. Define numerical features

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

# 2. Define categorical features

categorical_features = [
    "construction_type",
    "balcony",
    "furniture",
    "renovation",
    "location"
]

# 3. Define inputs and target

features = numerical_features + categorical_features

X = df[features]
y = df["price"]

# 4. Group potentially repeated apartments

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

# 5. Split the dataset

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("===== DATASET SPLIT =====")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Define models

models = {
    "Median Baseline": DummyRegressor(
        strategy="median"
    ),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

results = []

# 7. Train and evaluate models

for name, model in models.items():

    print("\nTraining:", name)

    preprocessor = ColumnTransformer(
        transformers=[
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
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test, predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"MAE: {mae:,.2f} AMD")
    print(f"RMSE: {rmse:,.2f} AMD")
    print(f"R2: {r2:.4f}")

# 8. Compare results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))

print("\nMachine learning evaluation completed!")