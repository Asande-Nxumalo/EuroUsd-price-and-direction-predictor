
import pandas as pd
import numpy as np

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

    returns = (
        np.log(
            h4["close"] / h4["close"].shift(1)
        ).dropna() * 100
    )

    return returns


def evaluate_garch():

    returns = prepare_returns()

    training_size = 500

    predicted_variances = []
    actual_variances = []
    timestamps = []

    for i in range(training_size, len(returns)):

        train = returns.iloc[:i]

        actual_return = float(returns.iloc[i])

        try:

            model = arch_model(
                train,
                mean="Zero",
                vol="GARCH",
                p=1,
                q=1,
                rescale=False
            )

            fitted = model.fit(disp="off")

            forecast = fitted.forecast(
                horizon=1
            )

            predicted_variance = float(
                forecast.variance.iloc[-1, 0]
            )

            actual_variance = actual_return ** 2

            predicted_variances.append(
                predicted_variance
            )

            actual_variances.append(
                actual_variance
            )

            timestamps.append(
                returns.index[i]
            )

        except Exception as error:

            print("GARCH forecast failed:", error)

    results = pd.DataFrame({
        "time": timestamps,
        "predicted_variance": predicted_variances,
        "actual_squared_return": actual_variances
    })

    if results.empty:
        raise ValueError("No valid GARCH forecasts.")

    results["predicted_volatility"] = np.sqrt(
        results["predicted_variance"]
    )

    results["actual_absolute_return"] = np.sqrt(
        results["actual_squared_return"]
    )

    # Mean absolute error of volatility forecasts
    volatility_mae = np.mean(
        np.abs(
            results["predicted_volatility"] -
            results["actual_absolute_return"]
        )
    )

    # QLIKE loss
    epsilon = 1e-10

    qlike = np.mean(
        np.log(
            results["predicted_variance"] + epsilon
        )
        +
        results["actual_squared_return"] /
        (results["predicted_variance"] + epsilon)
    )

    print("\nGARCH VOLATILITY EVALUATION")

    print("=" * 40)

    print("Number of forecasts:", len(results))

    print("Volatility MAE:", volatility_mae)

    print("QLIKE:", qlike)

    results.to_csv(
        "garch_evaluation_results.csv",
        index=False
    )

    print("\nGARCH evaluation saved.")

    return results


if __name__ == "__main__":
    evaluate_garch()
