
import pandas as pd
import numpy as np


def generate_performance_report(
    trade_history,
    initial_capital=1000
):

    """
    Calculate trading performance metrics.

    Required columns:
        profit_loss
        capital
    """

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    required_columns = {"profit_loss", "capital"}

    if not required_columns.issubset(trade_history.columns):
        raise ValueError("Trade history is missing required columns.")

    if trade_history.empty:
        return {
            "total_trades": 0,
            "final_capital": initial_capital,
            "total_return": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "max_drawdown": 0,
            "sharpe_ratio": None,
            "average_win": 0,
            "average_loss": 0
        }

    profits = trade_history["profit_loss"]

    winning_trades = profits[profits > 0]

    losing_trades = profits[profits < 0]

    total_trades = len(profits)

    final_capital = trade_history["capital"].iloc[-1]

    total_return = (
        (final_capital - initial_capital)
        / initial_capital
    ) * 100

    win_rate = (
        len(winning_trades) / total_trades
    ) * 100

    gross_profit = winning_trades.sum()

    gross_loss = abs(losing_trades.sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else float("inf")
    )

    average_win = (
        winning_trades.mean()
        if len(winning_trades) > 0 else 0
    )

    average_loss = (
        abs(losing_trades.mean())
        if len(losing_trades) > 0 else 0
    )

    peak = trade_history["capital"].cummax()

    drawdown = (
        (peak - trade_history["capital"]) / peak
    )

    max_drawdown = drawdown.max() * 100

    returns = profits / trade_history["capital"].shift(
        1
    ).fillna(initial_capital)

    sharpe_ratio = None

    if len(returns) > 1 and returns.std(ddof=1) > 0:

        sharpe_ratio = (
            returns.mean() / returns.std(ddof=1)
        ) * np.sqrt(len(returns))

    report = {

        "total_trades": total_trades,

        "final_capital": final_capital,

        "total_return": total_return,

        "win_rate": win_rate,

        "profit_factor": profit_factor,

        "max_drawdown": max_drawdown,

        "sharpe_ratio": sharpe_ratio,

        "average_win": average_win,

        "average_loss": average_loss

    }

    return report

import pandas as pd

sample_history = pd.DataFrame({

    "profit_loss": [
        20.00,
        20.40,
        -10.40,
        20.60,
        -10.51
    ],

    "capital": [
        1020.00,
        1040.40,
        1030.00,
        1050.60,
        1040.09
    ]

})

report = generate_performance_report(
    sample_history,
    initial_capital=1000
)

for metric, value in report.items():

    print(metric, ":", value)

