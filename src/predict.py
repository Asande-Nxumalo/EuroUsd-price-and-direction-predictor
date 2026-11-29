
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from data_collection import collect_data
from feature_engineering import create_features


def generate_prediction():

    print("=" * 45)
    print("EUR/USD QUANTITATIVE PREDICTOR")
    print("=" * 45)

    # Load hourly data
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

    # Keep only complete candles
    h4 = h4[h4["observations"] == 4].copy()

    h4 = h4.drop(columns=["observations"])

    # Calculate latest features
    featured = create_features(h4)

    if featured.empty:
        raise ValueError("Insufficient market data.")

    latest = featured.iloc[[-1]]

    # Load direction model
    direction_path = Path(
        "models/eurusd_direction_model.pkl"
    )

    # Load price model
    price_path = Path(
        "models/eurusd_price_model.pkl"
    )

    if not direction_path.exists():
        raise FileNotFoundError(
            "Train the direction model first."
        )

    if not price_path.exists():
        raise FileNotFoundError(
            "Train the price model first."
        )

    direction_artifact = joblib.load(direction_path)
    price_artifact = joblib.load(price_path)

    direction_model = direction_artifact["model"]
    direction_features = direction_artifact["features"]

    price_model = price_artifact["model"]
    price_features = price_artifact["features"]

    # Ensure features match training
    X_direction = latest[direction_features]
    X_price = latest[price_features]

    if X_direction.isna().any().any():
        raise ValueError("Missing direction features.")

    if X_price.isna().any().any():
        raise ValueError("Missing price features.")

    # Generate predictions
    up_probability = direction_model.predict_proba(
        X_direction
    )[0, 1]

    down_probability = 1 - up_probability

    predicted_direction = (
        "UP" if up_probability >= 0.5 else "DOWN"
    )

    predicted_return = price_model.predict(
        X_price
    )[0]

    current_price = float(latest["close"].iloc[0])

    predicted_price = (
        current_price * (1 + predicted_return)
    )

    predicted_pips = (
        predicted_price - current_price
    ) * 10000

    # Display results
    print("\nLATEST MARKET INFORMATION")

    print("Candle time:", latest.index[0])
    print("Current EUR/USD:", current_price)

    print("\nDIRECTION FORECAST")

    print("Predicted direction:", predicted_direction)

    print(
        "UP probability:",
        round(up_probability * 100, 2), "%"
    )

    print(
        "DOWN probability:",
        round(down_probability * 100, 2), "%"
    )

    print("\nPRICE FORECAST")

    print("Predicted return:", predicted_return)

    print("Predicted closing price:", round(predicted_price, 5))

    print("Predicted movement in pips:", round(predicted_pips, 2))

    print("\nForecast horizon: Next H4 candle")

    # Save forecast
    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)

    result = pd.DataFrame([{
        "candle_time": latest.index[0],
        "current_price": current_price,
        "direction": predicted_direction,
        "up_probability": up_probability,
        "down_probability": down_probability,
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_pips": predicted_pips
    }])

    result.to_csv(
        output_dir / "latest_prediction.csv",
        index=False
    )

    print("\nPrediction saved successfully.")
    return {
        "current_price": current_price,
        "direction": predicted_direction,
        "up_probability": up_probability,
        "down_probability": down_probability,
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_pips": predicted_pips
    }


if __name__ == "__main__":
    generate_prediction()
