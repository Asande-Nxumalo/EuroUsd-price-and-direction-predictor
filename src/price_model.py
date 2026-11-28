
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


def train_price_model():

    file_path = Path("data/eurusd_h4_features.csv")

    if not file_path.exists():
        raise FileNotFoundError(
            "Run build_dataset.py first."
        )

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    data = data.sort_index()

    target = "target_return"

    excluded = [
        "target_direction",
        "target_price",
        "target_return"
    ]

    features = [
        col for col in data.select_dtypes(
            include=[np.number]
        ).columns
        if col not in excluded
    ]

    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=features + [target]
    )

    X = data[features]
    y = data[target]

    # Chronological splitting
    n = len(data)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:validation_end]
    y_val = y.iloc[train_end:validation_end]

    X_test = X.iloc[validation_end:]
    y_test = y.iloc[validation_end:]

    # Candidate regression models
    models = {

        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }

    best_name = None
    best_score = np.inf

    # Compare validation performance
    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        mae = mean_absolute_error(
            y_val, predictions
        )

        print(name, "Validation MAE:", mae)

        if mae < best_score:
            best_score = mae
            best_name = name

    # Retrain selected model
    X_development = pd.concat([X_train, X_val])
    y_development = pd.concat([y_train, y_val])

    best_model = models[best_name]

    best_model.fit(
        X_development,
        y_development
    )

    # Evaluate on unseen data
    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    # Convert predicted returns into price changes
    current_prices = data["close"].iloc[validation_end:]

    predicted_prices = (
        current_prices * (1 + predictions)
    )

    actual_prices = data["target_price"].iloc[
        validation_end:
    ]

    price_mae = mean_absolute_error(
        actual_prices,
        predicted_prices
    )

    print("\nSELECTED MODEL:", best_name)
    print("Test return MAE:", mae)
    print("Test return RMSE:", rmse)
    print("Test price MAE:", price_mae)

    # Save model
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "features": features,
            "model_name": best_name
        },
        output_dir / "eurusd_price_model.pkl"
    )

    print("\nPrice model saved successfully.")


if __name__ == "__main__":
    train_price_model()
