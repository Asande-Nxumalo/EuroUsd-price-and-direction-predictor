
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA

from data_collection import collect_data


def prepare_h4_returns():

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


def compare_arima_models():

    returns = prepare_h4_returns()

    specifications = [
        (1, 0, 0),
        (0, 0, 1),
        (1, 0, 1),
        (2, 0, 1),
        (1, 0, 2),
        (2, 0, 2)
    ]

    results = []

    for order in specifications:

        print("\nTesting ARIMA", order)

        try:

            model = ARIMA(
                returns,
                order=order
            )

            fitted = model.fit()

            results.append({
                "model": str(order),
                "aic": fitted.aic,
                "bic": fitted.bic
            })

        except Exception as error:

            print("Model failed:", error)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values("aic")

    print("\nARIMA MODEL COMPARISON")

    print(results_df.to_string(index=False))

    results_df.to_csv(
        "arima_model_comparison.csv",
        index=False
    )

    return results_df


if __name__ == "__main__":
    compare_arima_models()
