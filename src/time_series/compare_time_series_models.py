
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

from data_collection import collect_data


def prepare_returns():

    hourly = collect_data().sort_index()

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

    returns = np.log(
        h4["close"] / h4["close"].shift(1)
    ).dropna()

    return returns


def evaluate_model(returns, order, use_garch=False):

    predictions = []
    actuals = []

    training_size = 500

    for i in range(training_size, len(returns)):

        train = returns.iloc[:i] * 100
        actual = returns.iloc[i] * 100

        try:

            arima = ARIMA(
                train,
                order=order
            )

            fitted = arima.fit()

            forecast = fitted.forecast(steps=1)

            predicted = float(forecast.iloc[0])

            if use_garch:

                garch = arch_model(
                    fitted.resid,
                    mean="Zero",
                    vol="GARCH",
                    p=1,
                    q=1,
                    rescale=False
                )

                garch_fit = garch.fit(disp="off")

                # Fit volatility model; ARIMA still
                # supplies the return forecast.

            predictions.append(predicted)

            actuals.append(float(actual))

        except Exception as error:

            print("Forecast failed:", error)

    if len(predictions) == 0:
        return None

    predictions = np.array(predictions)

    actuals = np.array(actuals)

    accuracy = np.mean(
        np.sign(predictions) == np.sign(actuals)
    ) * 100

    mae = np.mean(
        np.abs(predictions - actuals)
    )

    rmse = np.sqrt(
        np.mean((predictions - actuals) ** 2)
    )

    return {
        "model": (
            f"ARIMA-GARCH{order}"
            if use_garch else f"ARIMA{order}"
        ),
        "accuracy": accuracy,
        "mae": mae,
        "rmse": rmse,
        "forecasts": len(predictions)
    }


def compare_models():

    returns = prepare_returns()

    specifications = [
        ((1, 0, 1), False),
        ((2, 0, 1), False),
        ((1, 0, 2), False),
        ((1, 0, 1), True)
    ]

    results = []

    for order, use_garch in specifications:

        print("\nTesting:", order, "GARCH:", use_garch)

        result = evaluate_model(
            returns,
            order,
            use_garch
        )

        if result is not None:
            results.append(result)

    report = pd.DataFrame(results)

    print("\nMODEL COMPARISON")

    print(report.to_string(index=False))

    report.to_csv(
        "time_series_model_comparison.csv",
        index=False
    )

    return report


if __name__ == "__main__":
    compare_models()
