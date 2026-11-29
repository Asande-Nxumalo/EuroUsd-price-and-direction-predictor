
import pandas as pd


def backtest_strategy(
    data,
    initial_capital=1000,
    risk_percentage=0.01,
    reward_risk_ratio=2
):

    """
    Simulate a trading strategy using historical signals.

    Required columns:
        signal: BUY, SELL or HOLD
        outcome: WIN, LOSS or HOLD

    Returns:
        Trade history and performance statistics
    """

    capital = initial_capital

    trade_history = []

    peak_capital = initial_capital
    max_drawdown = 0

    for _, row in data.iterrows():

        signal = row["signal"]
        outcome = row["outcome"]

        if signal == "HOLD":
            continue

        risk_amount = capital * risk_percentage

        if outcome == "WIN":

            profit = risk_amount * reward_risk_ratio

        elif outcome == "LOSS":

            profit = -risk_amount

        else:
            continue

        capital += profit

        peak_capital = max(peak_capital, capital)

        drawdown = (
            (peak_capital - capital) / peak_capital
        )

        max_drawdown = max(max_drawdown, drawdown)

        trade_history.append({
            "signal": signal,
            "outcome": outcome,
            "profit_loss": profit,
            "capital": capital
        })

    results = pd.DataFrame(trade_history)

    if results.empty:
        return results, {
            "final_capital": capital,
            "total_trades": 0,
            "win_rate": 0,
            "total_return": 0,
            "max_drawdown": max_drawdown
        }

    winning_trades = results[
        results["profit_loss"] > 0
    ]

    losing_trades = results[
        results["profit_loss"] < 0
    ]

    total_trades = len(results)

    win_rate = (
        len(winning_trades) / total_trades
    ) * 100

    total_return = (
        (capital - initial_capital) / initial_capital
    ) * 100

    gross_profit = winning_trades["profit_loss"].sum()

    gross_loss = abs(
        losing_trades["profit_loss"].sum()
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else float("inf")
    )

    performance = {
        "final_capital": capital,
        "total_trades": total_trades,
        "win_rate": win_rate,
        "total_return": total_return,
        "max_drawdown": max_drawdown * 100,
        "profit_factor": profit_factor
    }

    return results, performance

sample_data = pd.DataFrame({

    "signal": [
        "BUY",
        "SELL",
        "BUY",
        "SELL",
        "BUY"
    ],

    "outcome": [
        "WIN",
        "WIN",
        "LOSS",
        "WIN",
        "LOSS"
    ]

})

trade_history, performance = backtest_strategy(
    sample_data
)

print(trade_history)

print("\nPerformance:")

for metric, value in performance.items():

    print(metric, ":", value)

