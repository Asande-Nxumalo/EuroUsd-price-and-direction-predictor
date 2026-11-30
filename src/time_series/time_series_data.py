
import pandas as pd
import numpy as np

from data_collection import collect_data


def prepare_h4_data():

    hourly = collect_data()

    hourly = hourly.sort_index()

    hourly = hourly[
        ~hourly.index.duplicated(keep="last")
    ]

    # Convert timestamps to UTC
    if hourly.index.tz is None:
        hourly.index = hourly.index.tz_localize("UTC")
    else:
        hourly.index = hourly.index.tz_convert("UTC")

    hourly["bar_time"] = hourly.index

    # Convert H1 candles into H4 candles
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
        observations=("open", "count"),
        first_bar=("bar_time", "first"),
        last_bar=("bar_time", "last")
    )

    # Require four consecutive hourly observations
    complete = (
        (h4["observations"] == 4) &
        (
            h4["last_bar"] - h4["first_bar"]
            == pd.Timedelta(hours=3)
        )
    )

    # Exclude candles that have not closed
    current_time = pd.Timestamp.now(tz="UTC")

    completed = complete & (h4.index <= current_time)

    h4 = h4.loc[completed].copy()

    h4 = h4.drop(
        columns=[
            "observations",
            "first_bar",
            "last_bar"
        ]
    )

    if h4.empty:
        raise ValueError("No completed H4 candles available.")

    return h4


def calculate_returns(h4):

    returns = np.log(
        h4["close"] / h4["close"].shift(1)
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    return returns


if __name__ == "__main__":

    h4 = prepare_h4_data()

    returns = calculate_returns(h4)

    print("\nTIME-SERIES DATA INFORMATION")
    print("H4 observations:", len(h4))
    print("Latest completed candle:", h4.index[-1])
    print("Latest closing price:", h4["close"].iloc[-1])
    print("Available returns:", len(returns))
