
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

    # Handle possible multi-level column names
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Standardise column names
    data.columns = [
        str(column).lower().replace(" ", "_")
        for column in data.columns
    ]

    # Keep relevant market information
    data = data[["open", "high", "low", "close", "volume"]]

    # Remove missing observations
    data = data.dropna()

    # Create project data directory
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    # Save historical prices
    output_file = output_dir / "eurusd_1h.csv"
    data.to_csv(output_file)

    print(f"Downloaded {len(data)} observations.")
    print(f"Saved market data to {output_file}")

    return data


if __name__ == "__main__":
    collect_data()
