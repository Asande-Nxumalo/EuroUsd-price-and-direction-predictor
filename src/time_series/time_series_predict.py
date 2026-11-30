
import pandas as pd
import numpy as np

from data_collection import collect_data
from time_series_model import (
    forecast_arima,
    forecast_garch
)


def generate_time_series_prediction():

    print("=" * 50)
    print("EUR/USD TIME-SERIES FORECAST")
    print("=" * 50)

    # Download hourly market data
    hourly = collect_data()

    hourly = hourly.sort_index()

    # Construct H4 candles
    h4 = hourly.resample(
        "4h",
        label="right",
        closed="left"
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        observations=("open", "count")
    )

    # Keep only complete H4 candles
    h4 = h4[h4["observations"] == 4].copy()

    h4 = h4.drop(columns=["observations"])

    if len(h4) < 150:
        raise ValueError("Insufficient H4 market data.")

    # Generate ARIMA forecast
    arima_result = forecast_arima(h4)

    # Generate GARCH forecast
    garch_result = forecast_garch(h4)

    current_price = float(h4["close"].iloc[-1])

    predicted_price = arima_result["predicted_price"]

    predicted_return = arima_result["predicted_return"]

    predicted_pips = (
        predicted_price - current_price
    ) * 10000

    predicted_direction = (
        "UP" if predicted_return > 0 else "DOWN"
    )

    print("\nLATEST MARKET INFORMATION")

    print("Last H4 candle:", h4.index[-1])

    print("Current EUR/USD:", current_price)

    print("\nARIMA FORECAST")

    print("Predicted direction:", predicted_direction)

    print("Predicted return:", predicted_return)

    print("Predicted price:", round(predicted_price, 5))

    print("Predicted movement:", round(predicted_pips, 2), "pips")

    print("\nGARCH VOLATILITY FORECAST")

    print(
        "Expected volatility:",
        round(garch_result["forecast_volatility_pct"], 5),
        "%"
    )

    print("\nForecast horizon: Next H4 candle")

    # Save predictions
    output_dir = "predictions"

    from pathlib import Path

    Path(output_dir).mkdir(exist_ok=True)

    result = pd.DataFrame([{
        "candle_time": h4.index[-1],
        "current_price": current_price,
        "predicted_direction": predicted_direction,
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_pips": predicted_pips,
        "forecast_volatility_pct":
            garch_result["forecast_volatility_pct"]
    }])

    result.to_csv(
        Path(output_dir) / "time_series_prediction.csv",
        index=False
    )

    print("\nTime-series forecast saved successfully.")

    return result


if __name__ == "__main__":
    generate_time_series_prediction()
