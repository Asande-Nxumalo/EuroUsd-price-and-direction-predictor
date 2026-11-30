
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA

from data_collection import collect_data


def prepare_data():

    hourly = collect_data()

    hourly = hourly.sort_index()

    h4 = hourly.resample(
        "4h",
        label="right",
        closed="left"
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        observations=("open", "count")
    )

    h4 = h4[h4["observations"] == 4].copy()

    h4 = h4.drop(columns=["observations"])

    returns = np.log(
        h4["close"] / h4["close"].shift(1)
    ).dropna()

    return returns


def walk_forward_test():

    returns = prepare_data()

    order = (1, 0, 1)

    training_size = 500

    predictions = []

    actuals = []

    timestamps = []

    for i in range(training_size, len(returns)):

        train = returns.iloc[:i]

        actual = returns.iloc[i]

        try:

            model = ARIMA(
                train,
                order=order
            )

            fitted = model.fit()

            forecast = fitted.forecast(steps=1)

            predicted = float(forecast.iloc[0])

            predictions.append(predicted)

            actuals.append(float(actual))

            timestamps.append(returns.index[i])

        except Exception as error:

            print("Forecast failed:", error)

    results = pd.DataFrame({
        "time": timestamps,
        "predicted_return": predictions,
        "actual_return": actuals
    })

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

    results["correct_direction"] = (
        results["predicted_direction"] ==
        results["actual_direction"]
    )

    directional_accuracy = (
        results["correct_direction"].mean() * 100
    )

    mae = np.mean(
        np.abs(
            results["predicted_return"] -
            results["actual_return"]
        )
    )

    rmse = np.sqrt(
        np.mean(
            (
                results["predicted_return"] -
                results["actual_return"]
            ) ** 2
        )
    )

    print("\nWALK-FORWARD RESULTS")

    print(
        "Directional accuracy:",
        round(directional_accuracy, 2),
        "%"
    )

    print("MAE:", mae)

    print("RMSE:", rmse)

    results.to_csv(
        "arima_walk_forward_results.csv",
        index=False
    )

    print("\nResults saved successfully.")

    return results


if __name__ == "__main__":
    walk_forward_test()
