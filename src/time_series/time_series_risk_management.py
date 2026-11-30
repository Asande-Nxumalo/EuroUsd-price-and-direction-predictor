
def calculate_position_size(
    account_balance,
    risk_percentage,
    stop_loss_pips,
    pip_value_per_lot=10
):

    if account_balance <= 0:
        raise ValueError("Account balance must be positive.")

    if not 0 < risk_percentage <= 1:
        raise ValueError("Risk percentage must be between 0 and 1.")

    if stop_loss_pips <= 0:
        raise ValueError("Stop loss must be positive.")

    if pip_value_per_lot <= 0:
        raise ValueError("Pip value must be positive.")

    # Calculate money to risk
    risk_amount = (
        account_balance * risk_percentage
    )

    # Calculate position size
    position_size = (
        risk_amount /
        (stop_loss_pips * pip_value_per_lot)
    )

    return {
        "risk_amount": risk_amount,
        "position_size_lots": position_size
    }


def calculate_trade_levels(
    entry_price,
    direction,
    stop_loss_pips,
    reward_risk_ratio=2
):

    if direction not in ["UP", "DOWN"]:
        raise ValueError("Direction must be UP or DOWN.")

    if entry_price <= 0 or stop_loss_pips <= 0:
        raise ValueError("Price and stop distance must be positive.")

    if reward_risk_ratio <= 0:
        raise ValueError("Reward-risk ratio must be positive.")

    pip_size = 0.0001

    stop_distance = stop_loss_pips * pip_size

    target_distance = (
        stop_distance * reward_risk_ratio
    )

    if direction == "UP":

        stop_loss = entry_price - stop_distance

        take_profit = entry_price + target_distance

    else:

        stop_loss = entry_price + stop_distance

        take_profit = entry_price - target_distance

    return {
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk_reward_ratio": reward_risk_ratio
    }


if __name__ == "__main__":

    account_balance = 1000

    risk_percentage = 0.01

    stop_loss_pips = 20

    position = calculate_position_size(
        account_balance,
        risk_percentage,
        stop_loss_pips
    )

    print("\nPOSITION SIZING")

    print("Risk amount:", position["risk_amount"])

    print(
        "Position size:",
        round(position["position_size_lots"], 3),
        "lots"
    )

    levels = calculate_trade_levels(
        entry_price=1.16000,
        direction="UP",
        stop_loss_pips=20
    )

    print("\nTRADE LEVELS")

    print("Entry:", levels["entry_price"])

    print("Stop loss:", levels["stop_loss"])

    print("Take profit:", levels["take_profit"])
