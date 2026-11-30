
import pandas as pd
import numpy as np


def create_features(data):

    data = data.copy()

    # Ensure chronological order
    data = data.sort_index()

    # Moving averages
    data["ema_20"] = (
        data["close"].ewm(span=20, adjust=False).mean()
    )

    data["ema_50"] = (
        data["close"].ewm(span=50, adjust=False).mean()
    )

    # Price returns
    data["return_1"] = data["close"].pct_change()
    data["return_5"] = data["close"].pct_change(5)

    # RSI
    delta = data["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = data["close"].ewm(
        span=12, adjust=False
    ).mean()

    ema_26 = data["close"].ewm(
        span=26, adjust=False
    ).mean()

    data["macd"] = ema_12 - ema_26

    data["macd_signal"] = data["macd"].ewm(
        span=9, adjust=False
    ).mean()

    # Average True Range
    previous_close = data["close"].shift(1)

    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    data["atr_14"] = true_range.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    # Bollinger Bands
    rolling_mean = data["close"].rolling(20).mean()
    rolling_std = data["close"].rolling(20).std()

    data["bb_upper"] = rolling_mean + (2 * rolling_std)
    data["bb_lower"] = rolling_mean - (2 * rolling_std)

    # Candle characteristics
    data["candle_range"] = data["high"] - data["low"]

    data["body_size"] = (
        data["close"] - data["open"]
    ).abs()

    # Remove incomplete observations
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()

    return data

def create_time_series_features(h4_data):

    data = h4_data.copy()

    # Ensure chronological order
    data = data.sort_index()

    # Remove duplicate timestamps
    data = data[~data.index.duplicated(keep="last")]

    # Validate closing prices
    data["close"] = pd.to_numeric(
        data["close"], errors="coerce"
    )

    data = data.dropna(subset=["close"])

    if (data["close"] <= 0).any():
        raise ValueError("Closing prices must be positive.")

    # Calculate logarithmic returns
    data["log_return"] = np.log(
        data["close"] / data["close"].shift(1)
    )

    # Percentage-scaled returns for GARCH
    data["return_pct"] = data["log_return"] * 100

    # Historical return lags
    for lag in [1, 2, 3, 6, 12]:
        data[f"return_lag_{lag}"] = (
            data["log_return"].shift(lag)
        )

    # Absolute and squared returns
    data["absolute_return"] = data["log_return"].abs()

    data["squared_return"] = data["log_return"] ** 2

    # Rolling volatility
    for window in [6, 12, 24]:
        data[f"volatility_{window}"] = (
            data["log_return"].rolling(window).std()
        )

    # Remove invalid observations
    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna()

    return data



if __name__ == "__main__":
    print("Feature engineering module ready.")
