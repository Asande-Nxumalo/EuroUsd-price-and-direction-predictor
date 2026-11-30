
import yfinance as yf
import pandas as pd
from pathlib import Path


# Project configuration
SYMBOL = "EURUSD=X"
TIMEFRAME = "1h"
PERIOD = "700d"


def collect_data():

    print("Downloading EUR/USD historical data...")

    data = yf.download(
        SYMBOL,
        period=PERIOD,
        interval=TIMEFRAME,
        auto_adjust=False,
        progress=False
    )

    if data.empty:
        raise ValueError("No market data received.")

    # Handle multi-level columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Standardise column names
    data.columns = [
        str(column).lower().replace(" ", "_")
        for column in data.columns
    ]

    # Keep relevant market information
    data = data[
        ["open", "high", "low", "close", "volume"]
    ].copy()

    # Sort observations chronologically
    data = data.sort_index()

    # Remove duplicate timestamps
    data = data[~data.index.duplicated(keep="last")]

    # Remove missing observations
    data = data.dropna()

    # Validate prices
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Invalid price observations detected.")

    # Create project data directory
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    # Save historical prices
    output_file = output_dir / "eurusd_1h.csv"
    data.to_csv(output_file)

    print("\nDATA COLLECTION REPORT")
    print("=" * 40)

    print(f"Observations: {len(data)}")
    print(f"First observation: {data.index.min()}")
    print(f"Last observation: {data.index.max()}")

    print(f"Missing values:\n{data.isna().sum()}")

    print(f"\nSaved market data to {output_file}")

    return data


if __name__ == "__main__":
    collect_data()
