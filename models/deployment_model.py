import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "final_rentals.csv")

df["original_location"] = df["location"]
df["location"] = df["district"].fillna("unknown")

deployment = df.drop(columns=[
    "address",
    "datetime",
    "district",
    "price_per_m2",
    "original_location"
])

deployment.to_csv(
    ROOT / "data" / "deployment_rentals.csv",
    index=False
)

# 1. Define model features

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

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# 3. Configure preprocessing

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

# 4. Create final model

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=10))
])

# 5. Train and evaluate

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

median_error = np.median(
    np.abs(y_test.to_numpy() - predictions)
)

print("===== FINAL MODEL EVALUATION =====")

print("Selected model: Ridge Regression")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(f"MAE: {mae:,.2f} AMD")
print(f"RMSE: {rmse:,.2f} AMD")
print(f"R2: {r2:.4f}")
print(f"Median absolute error: {median_error:,.2f} AMD")

# 6. Save evaluation metrics

metrics = {
    "model": "Ridge Regression",
    "alpha": 10,
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2),
    "median_absolute_error": float(median_error),
    "data_period": "November 2022 - January 2023",
    "evaluation": "Previously inspected grouped holdout"
}

with open(
    ROOT / "docs" / "deployment_model_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# 7. Save test predictions

evaluation = pd.DataFrame({
    "actual_price": y_test.to_numpy(),
    "predicted_price": predictions
})

evaluation["absolute_error"] = (
    evaluation["actual_price"]
    - evaluation["predicted_price"]
).abs()

evaluation.to_csv(
    ROOT / "data" / "deployment_predictions.csv",
    index=False
)

# 8. Save trained model

model_path = ROOT / "models" / "deployment_model.joblib"

joblib.dump(pipeline, model_path)

# 9. Verify saved model

loaded_model = joblib.load(model_path)

sample = X_test.iloc[[0]]

sample_prediction = loaded_model.predict(sample)[0]

print("\n===== SAMPLE PREDICTION =====")
print(f"Actual rent: {y_test.iloc[0]:,.2f} AMD")
print(f"Predicted rent: {sample_prediction:,.2f} AMD")

print("\nModel saved successfully!")
print(model_path)
