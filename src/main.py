
from predict import generate_prediction
from strategy_engine import generate_signal
from risk_management import calculate_risk_amount


def main():

    print("=" * 45)
    print("EUR/USD TRADING SYSTEM")
    print("=" * 45)

    # 1. Generate machine learning predictions
    prediction = generate_prediction()

    direction = prediction["direction"]

    # 2. Get confidence for predicted direction
    if direction == "UP":
        confidence = prediction["up_probability"]
    else:
        confidence = prediction["down_probability"]

    # 3. Generate trading signal
    signal = generate_signal(
        direction,
        confidence
    )

    # 4. Display trading decision
    print("\nTRADING DECISION")

    print("Signal:", signal)

    print("Confidence:", round(confidence * 100, 2), "%")

    print("Current price:", prediction["current_price"])

    print("Predicted price:", prediction["predicted_price"])

    print("Predicted pips:", prediction["predicted_pips"])

    # 5. Calculate risk budget
    capital = 1000

    if signal != "HOLD":

        risk_amount = calculate_risk_amount(
            capital,
            risk_percentage=0.01
        )

        print("\nRISK MANAGEMENT")

        print("Account capital: $", capital)

        print("Planned risk: $", risk_amount)

    else:

        print("\nNo trade: confidence below threshold.")

    print("\nSystem execution completed.")


if __name__ == "__main__":
    main()
