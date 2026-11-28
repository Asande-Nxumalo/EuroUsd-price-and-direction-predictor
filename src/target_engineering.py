
import pandas as pd
import numpy as np


def create_targets(data):

    data = data.copy()

    # Next H4 candle closing price
    data["target_price"] = data["close"].shift(-1)

    # Next candle percentage return
    data["target_return"] = (
        data["target_price"] / data["close"]
    ) - 1

    # Direction prediction
    data["target_direction"] = np.where(
        data["target_return"] > 0,
        1,
        0
    )

    # Remove final observation because
    # its future closing price is unknown
    data = data.iloc[:-1].copy()

    return data


if __name__ == "__main__":
    print("Prediction target module ready.")
