
import pandas as pd
import numpy as np

from pathlib import Path
from data_collection import collect_data


# IMPORTANT:
# Replace this with your broker's actual
# estimated round-trip trading cost in pips.
TRADING_COST_PIPS = 1.0


def prepare_market_data():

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

    h4["entry_price"] = h4["close"].shift(1)
    h4["exit_price"] = h4["close"]

    h4 = h4.dropna()

    market = h4.reset_index()

    market = market.rename(
        columns={market.columns[0]: "time"}
    )

    market["time"] = pd.to_datetime(
        market["time"], utc=True
    )

    return market[
        ["time", "entry_price", "exit_price"]
    ]


def run_backtest():

    results_file = Path(
        "arima_walk_forward_results.csv"
    )

    if not results_file.exists():
        raise FileNotFoundError(
            "Run walk_forward_test.py first."
        )

    forecasts = pd.read_csv(results_file)

    forecasts["time"] = pd.to_datetime(
        forecasts["time"], utc=True
    )

    market = prepare_market_data()

    # Match forecasts with their actual H4 prices
    results = forecasts.merge(
        market,
        on="time",
        how="inner"
    )

    if results.empty:
        raise ValueError(
            "Could not match forecasts with H4 prices."
        )

    # Generate trading signals
    results["signal"] = np.where(
        results["predicted_return"] > 0,
        1,
        np.where(
            results["predicted_return"] < 0,
            -1,
            0
        )
    )

    # Calculate actual price movement in pips
    results["market_movement_pips"] = (
        results["exit_price"] -
        results["entry_price"]
    ) * 10000

    # Calculate trading profit before costs
    results["gross_pips"] = (
        results["signal"] *
        results["market_movement_pips"]
    )

    # Subtract round-trip costs
    results["net_pips"] = np.where(
        results["signal"] != 0,
        results["gross_pips"] - TRADING_COST_PIPS,
        0
    )

    # Calculate cumulative performance
    results["cumulative_pips"] = (
        results["net_pips"].cumsum()
    )

    results["running_peak"] = (
        results["cumulative_pips"].cummax()
    )

    results["drawdown_pips"] = (
        results["cumulative_pips"] -
        results["running_peak"]
    )

    # Only count actual trades
    trades = results[results["signal"] != 0].copy()

    if trades.empty:
        raise ValueError("No trades were generated.")

    winning_trades = (
        trades["net_pips"] > 0
    ).sum()

    losing_trades = (
        trades["net_pips"] < 0
    ).sum()

    win_rate = (
        winning_trades / len(trades)
    ) * 100

    total_profit = trades.loc[
        trades["net_pips"] > 0,
        "net_pips"
    ].sum()

    total_loss = abs(
        trades.loc[
            trades["net_pips"] < 0,
            "net_pips"
        ].sum()
    )

    profit_factor = (
        total_profit / total_loss
        if total_loss > 0 else np.inf
    )

    net_profit = trades["net_pips"].sum()

    max_drawdown = abs(
        results["drawdown_pips"].min()
    )

    print("\nEUR/USD TRADING BACKTEST")

    print("=" * 40)

    print("Total trades:", len(trades))

    print("Winning trades:", winning_trades)

    print("Losing trades:", losing_trades)

    print("Win rate:", round(win_rate, 2), "%")

    print("Gross profit:", round(
        trades["gross_pips"].sum(), 2
    ), "pips")

    print("Net profit:", round(net_profit, 2), "pips")

    print("Profit factor:", round(profit_factor, 2))

    print("Maximum drawdown:", round(
        max_drawdown, 2
    ), "pips")

    print(
        "Trading cost per trade:",
        TRADING_COST_PIPS,
        "pips"
    )

    results.to_csv(
        "arima_trading_backtest.csv",
        index=False
    )

    print("\nBacktest results saved.")

    return results


if __name__ == "__main__":
    run_backtest()
