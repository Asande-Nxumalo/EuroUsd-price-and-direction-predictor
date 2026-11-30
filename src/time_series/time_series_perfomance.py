
import pandas as pd
import numpy as np


def evaluate_forecasts(file_path):

    results = pd.read_csv(file_path)

    required_columns = [
        "predicted_return",
        "actual_return"
    ]

    for column in required_columns:
        if column not in results.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    results = results.dropna(
        subset=required_columns
    )

    if results.empty:
        raise ValueError("No valid forecasts found.")

    # Determine predicted and actual directions
    results["predicted_direction"] = np.where(
        results["predicted_return"] > 0,
        1,
        -1
    )

    results["actual_direction"] = np.where(
        results["actual_return"] > 0,
        1,
        -1
    )

    # Directional accuracy
    accuracy = (
        results["predicted_direction"] ==
        results["actual_direction"]
    ).mean() * 100

    # Forecast errors
    errors = (
        results["predicted_return"] -
        results["actual_return"]
    )

    mae = np.abs(errors).mean()

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    # Forecast distribution
    up_predictions = (
        results["predicted_direction"] == 1
    ).mean() * 100

    down_predictions = (
        results["predicted_direction"] == -1
    ).mean() * 100

    print("\nTIME-SERIES PERFORMANCE REPORT")

    print("=" * 40)

    print("Number of forecasts:", len(results))

    print("Directional accuracy:", round(accuracy, 2), "%")

    print("MAE:", mae)

    print("RMSE:", rmse)

    print("UP forecasts:", round(up_predictions, 2), "%")

    print("DOWN forecasts:", round(down_predictions, 2), "%")

    print(
        "Average predicted return:",
        results["predicted_return"].mean()
    )

    print(
        "Average actual return:",
        results["actual_return"].mean()
    )

    return {
        "accuracy": accuracy,
        "mae": mae,
        "rmse": rmse,
        "up_predictions": up_predictions,
        "down_predictions": down_predictions
    }


if __name__ == "__main__":

    evaluate_forecasts(
        "arima_walk_forward_results.csv"
    )
