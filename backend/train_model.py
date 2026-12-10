
import os
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
REFERENCE_YEAR = 2025

PERISHABLE_TYPES = {
    "Dairy", "Meat", "Fruits and Vegetables",
    "Breads", "Seafood", "Frozen Foods", "Breakfast"
}

MODEL_FEATURES = [
    "Product_Weight",
    "Product_Sugar_Content",
    "Product_Allocated_Area",
    "Product_MRP",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
    "Product_Id_char",
    "Store_Age_Years",
    "Product_Type_Category"
]

TARGET = "Product_Store_Sales_Total"


def engineer_features(data):
    out = data.copy()

    out["Product_Sugar_Content"] = (
        out["Product_Sugar_Content"].replace({"reg": "Regular"})
    )

    out["Product_Id_char"] = (
        out["Product_Id"].astype(str).str[:2]
    )

    out["Store_Age_Years"] = (
        REFERENCE_YEAR -
        pd.to_numeric(out["Store_Establishment_Year"], errors="coerce")
    )

    out["Product_Type_Category"] = np.where(
        out["Product_Type"].isin(PERISHABLE_TYPES),
        "Perishables",
        "Non Perishables"
    )

    return out


def main():
    data_path = BASE_DIR / "SuperKart.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. "
            "Check that the uploaded file is named SuperKart.csv"
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    print("Dataset shape:", df.shape)

    model_df = engineer_features(df)

    X = model_df[MODEL_FEATURES].copy()
    y = model_df[TARGET].copy()

    numeric_features = [
        "Product_Weight",
        "Product_Allocated_Area",
        "Product_MRP",
        "Store_Age_Years"
    ]

    categorical_features = [
        c for c in MODEL_FEATURES if c not in numeric_features
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    rf_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    param_distributions = {
        "model__n_estimators": [100, 180, 250],
        "model__max_depth": [None, 8, 12, 18],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [0.7, 0.9, 1.0]
    }

    cv = KFold(
        n_splits=2,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        rf_pipeline,
        param_distributions=param_distributions,
        n_iter=5,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    print("Training Random Forest...")
    search.fit(X_train, y_train)

    model = search.best_estimator_

    print("Best parameters:", search.best_params_)
    print("Best CV RMSE:", -search.best_score_)

    predictions = model.predict(X_test)

    from sklearn.metrics import mean_squared_error, r2_score

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("Test RMSE:", rmse)
    print("Test R2:", r2)

    model_path = BASE_DIR / "superkart_model.joblib"
    joblib.dump(model, model_path)

    print("Model saved successfully:", model_path)


if __name__ == "__main__":
    main()
