
def generate_signal(direction, probability, threshold=0.60):

    if not 0 <= probability <= 1:
        raise ValueError("Invalid probability.")

    if not 0 < threshold <= 1:
        raise ValueError("Invalid threshold.")

    if direction not in ["UP", "DOWN"]:
        raise ValueError("Direction must be UP or DOWN.")

    if probability < threshold:
        return "HOLD"

    if direction == "UP":
        return "BUY"

    return "SELL"


if __name__ == "__main__":

    print(generate_signal("UP", 0.85))
    print(generate_signal("DOWN", 0.75))
    print(generate_signal("UP", 0.52))

