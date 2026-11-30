
import pandas as pd
import numpy as np

from pathlib import Path

from data_collection import collect_data
from arima_garch_model import forecast_arima_garch


def generate_arima_garch_prediction():

    print("=" * 50)
    print("EUR/USD ARIMA-GARCH FORECAST")
    print("=" * 50)

    # Download hourly data
    hourly = collect_data()

    hourly = hourly.sort_index()

    # Convert H1 data into H4 candles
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

    # Keep complete H4 candles
    h4 = h4[h4["observations"] == 4].copy()

    h4 = h4.drop(columns=["observations"])

    if len(h4) < 150:
        raise ValueError("Insufficient H4 data.")

    # Generate ARIMA-GARCH forecast
    forecast = forecast_arima_garch(h4)

    current_price = float(h4["close"].iloc[-1])

    predicted_price = forecast["predicted_price"]

    predicted_return = forecast["predicted_return"]

    predicted_pips = (
        predicted_price - current_price
    ) * 10000

    direction = (
        "UP" if predicted_return > 0 else "DOWN"
    )

    volatility = forecast[
        "predicted_volatility_pct"
    ]

    print("\nLATEST MARKET INFORMATION")

    print("Last H4 candle:", h4.index[-1])

    print("Current EUR/USD:", current_price)

    print("\nARIMA-GARCH FORECAST")

    print("Predicted direction:", direction)

    print("Predicted return:", predicted_return)

    print("Predicted price:", round(predicted_price, 5))

    print("Predicted movement:", round(predicted_pips, 2), "pips")

    print("\nVOLATILITY FORECAST")

    print("Expected volatility:", round(volatility, 5), "%")

    print("\nForecast horizon: Next H4 candle")

    # Save results
    output_dir = Path("predictions")

    output_dir.mkdir(exist_ok=True)

    result = pd.DataFrame([{
        "candle_time": h4.index[-1],
        "current_price": current_price,
        "direction": direction,
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_pips": predicted_pips,
        "predicted_volatility_pct": volatility
    }])

    result.to_csv(
        output_dir / "arima_garch_prediction.csv",
        index=False
    )

    print("\nForecast saved successfully.")

    return result


if __name__ == "__main__":
    generate_arima_garch_prediction()
