
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error
)


def evaluate_models():

    data_path = Path("data/eurusd_h4_features.csv")
    models_path = Path("models")

    if not data_path.exists():
        raise FileNotFoundError("Dataset not found.")

    data = pd.read_csv(
        data_path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    results = {}

    # Chronological test period
    n = len(data)
    test_start = int(n * 0.85)

    print("EUR/USD MODEL EVALUATION")
    print("=" * 40)

    # --------------------------------
    # DIRECTION MODEL
    # --------------------------------

    direction_path = (
        models_path / "eurusd_direction_model.pkl"
    )

    if direction_path.exists():

        artifact = joblib.load(direction_path)

        model = artifact["model"]
        features = artifact["features"]

        evaluation_data = data.dropna(
            subset=features + ["target_direction"]
        )

        test = evaluation_data.iloc[test_start:]

        X_test = test[features]
        y_test = test["target_direction"].astype(int)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        print("\nDIRECTION MODEL")
        print("-" * 30)

        print(
            "Accuracy:",
            accuracy_score(y_test, predictions)
        )

        print(
            "Balanced accuracy:",
            balanced_accuracy_score(
                y_test, predictions
            )
        )

        if y_test.nunique() == 2:

            print(
                "ROC-AUC:",
                roc_auc_score(
                    y_test, probabilities
                )
            )

            print(
                "Brier score:",
                brier_score_loss(
                    y_test, probabilities
                )
            )

        print(
            "Test observations:",
            len(y_test)
        )

        results["direction"] = {
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, predictions
            )
        }

    else:
        print("Direction model not found.")

    # --------------------------------
    # PRICE MODEL
    # --------------------------------

    price_path = (
        models_path / "eurusd_price_model.pkl"
    )

    if price_path.exists():

        artifact = joblib.load(price_path)

        model = artifact["model"]
        features = artifact["features"]

        evaluation_data = data.dropna(
            subset=features + [
                "target_return",
                "target_price",
                "close"
            ]
        )

        test = evaluation_data.iloc[test_start:]

        X_test = test[features]

        actual_returns = test["target_return"]
        actual_prices = test["target_price"]

        predicted_returns = model.predict(X_test)

        predicted_prices = (
            test["close"] *
            (1 + predicted_returns)
        )

        print("\nPRICE MODEL")
        print("-" * 30)

        print(
            "Return MAE:",
            mean_absolute_error(
                actual_returns,
                predicted_returns
            )
        )

        print(
            "Return RMSE:",
            np.sqrt(
                mean_squared_error(
                    actual_returns,
                    predicted_returns
                )
            )
        )

        print(
            "Price MAE:",
            mean_absolute_error(
                actual_prices,
                predicted_prices
            )
        )

        # Naive benchmark: predict no price change
        naive_prices = test["close"]

        print(
            "Naive price MAE:",
            mean_absolute_error(
                actual_prices,
                naive_prices
            )
        )

        print(
            "Test observations:",
            len(test)
        )

        results["price"] = {
            "price_mae": mean_absolute_error(
                actual_prices,
                predicted_prices
            ),
            "naive_price_mae": mean_absolute_error(
                actual_prices,
                naive_prices
            )
        }

    else:
        print("Price model not found.")

    print("\nEVALUATION COMPLETE")

    return results


if __name__ == "__main__":
    evaluate_models()
