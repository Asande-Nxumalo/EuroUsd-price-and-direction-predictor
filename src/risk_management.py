
def calculate_risk_amount(capital, risk_percentage=0.01):

    """
    Calculate the money we are willing to risk.

    Parameters:
        capital: Current trading account balance
        risk_percentage: Percentage of capital to risk

    Returns:
        Amount of money at risk
    """

    if capital <= 0:
        raise ValueError("Capital must be positive.")

    if not 0 < risk_percentage <= 1:
        raise ValueError("Risk percentage must be between 0 and 1.")

    risk_amount = capital * risk_percentage

    return risk_amount


def calculate_position_size(
    capital,
    entry_price,
    stop_loss,
    risk_percentage=0.01,
    pip_value_per_standard_lot=10
):

    """
    Calculate EUR/USD position size in standard lots.

    Assumes the account currency is USD.

    Returns:
        Position size in standard lots
    """

    if entry_price <= 0 or stop_loss <= 0:
        raise ValueError("Prices must be positive.")

    if entry_price == stop_loss:
        raise ValueError("Entry and stop-loss cannot be equal.")

    if pip_value_per_standard_lot <= 0:
        raise ValueError("Pip value must be positive.")

    risk_amount = calculate_risk_amount(
        capital,
        risk_percentage
    )

    pip_distance = abs(entry_price - stop_loss) / 0.0001

    risk_per_standard_lot = (
        pip_distance * pip_value_per_standard_lot
    )

    position_size = risk_amount / risk_per_standard_lot

    return position_size

capital = 1000

risk = calculate_risk_amount(capital)

position = calculate_position_size(
    capital=capital,
    entry_price=1.0850,
    stop_loss=1.0800
)

print("Risk amount: $", risk)
print("Position size:", position, "lots")
