
import pandas as pd
from pathlib import Path

from feature_engineering import create_features
from target_engineering import create_targets


def build_dataset():

    input_file = Path("data/eurusd_1h.csv")
    output_file = Path("data/eurusd_h4_features.csv")

    if not input_file.exists():
        raise FileNotFoundError(
            "Hourly data not found. Run data_collection.py first."
        )

    # Load hourly market data
    hourly = pd.read_csv(
        input_file,
        index_col=0,
        parse_dates=True
    )

    hourly.index = pd.to_datetime(
        hourly.index, utc=True
    )

    hourly = hourly.sort_index()

    # Construct four-hour candles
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

    # Keep complete four-hour groups only
    h4 = h4[h4["observations"] == 4].copy()

    h4 = h4.drop(columns=["observations"])

    # Calculate technical and statistical features
    featured_data = create_features(h4)

    # Create future prediction targets
    final_data = create_targets(featured_data)

    # Save the machine learning dataset
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    final_data.to_csv(output_file)

    print("Dataset successfully created.")
    print("Number of observations:", len(final_data))
    print("Number of features:", len(final_data.columns))
    print("Saved to:", output_file)


if __name__ == "__main__":
    build_dataset()
