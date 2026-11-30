
import pandas as pd

from pathlib import Path


def load_report(filename):

    path = Path(filename)

    if not path.exists():
        print(f"\nReport not available: {filename}")
        return None

    return pd.read_csv(path)


def display_dashboard():

    print("=" * 55)
    print("EUR/USD TIME-SERIES MODEL DASHBOARD")
    print("=" * 55)

    # 1. ARIMA model selection
    arima = load_report(
        "arima_model_comparison.csv"
    )

    if arima is not None:

        print("\nARIMA MODEL COMPARISON")

        print(arima.to_string(index=False))

    # 2. Walk-forward results
    walk_forward = load_report(
        "arima_walk_forward_results.csv"
    )

    if walk_forward is not None:

        print("\nARIMA WALK-FORWARD PERFORMANCE")

        if not walk_forward.empty:

            accuracy = (
                walk_forward["correct_direction"].mean()
                * 100
            )

            print(
                "Directional accuracy:",
                round(accuracy, 2),
                "%"
            )

            print(
                "Forecasts:",
                len(walk_forward)
            )

    # 3. GARCH evaluation
    garch = load_report(
        "garch_evaluation_results.csv"
    )

    if garch is not None:

        print("\nGARCH VOLATILITY EVALUATION")

        if not garch.empty:

            print(
                "Average predicted volatility:",
                round(
                    garch["predicted_volatility"].mean(),
                    5
                )
            )

            print(
                "Average actual absolute return:",
                round(
                    garch["actual_absolute_return"].mean(),
                    5
                )
            )

    # 4. Model comparison
    comparison = load_report(
        "time_series_model_comparison.csv"
    )

    if comparison is not None:

        print("\nTIME-SERIES MODEL COMPARISON")

        print(comparison.to_string(index=False))

    # 5. Trading backtest
    backtest = load_report(
        "arima_trading_backtest.csv"
    )

    if backtest is not None:

        print("\nTRADING BACKTEST")

        if not backtest.empty:

            print(
                "Net profit:",
                round(backtest["net_pips"].sum(), 2),
                "pips"
            )

            print(
                "Maximum drawdown:",
                round(
                    abs(backtest["drawdown_pips"].min()),
                    2
                ),
                "pips"
            )

    print("\n" + "=" * 55)

    print("DASHBOARD REPORT COMPLETE")

    print("=" * 55)


if __name__ == "__main__":
    display_dashboard()
