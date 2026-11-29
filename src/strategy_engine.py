
def generate_signal(direction, probability, threshold=0.60):

    """
    Convert machine learning predictions into trading signals.

    Parameters:
        direction: Predicted market direction (UP or DOWN)
        probability: Model confidence (between 0 and 1)
        threshold: Minimum confidence required

    Returns:
        BUY, SELL or HOLD
    """

    if probability < 0 or probability > 1:
        raise ValueError("Probability must be between 0 and 1.")

    if direction not in ["UP", "DOWN"]:
        raise ValueError("Direction must be UP or DOWN.")

    if probability < threshold:
        return "HOLD"

    if direction == "UP":
        return "BUY"

    if direction == "DOWN":
        return "SELL"

    return "HOLD"

# Test our strategy engine

signal_1 = generate_signal("UP", 0.85)
signal_2 = generate_signal("DOWN", 0.75)
signal_3 = generate_signal("UP", 0.52)

print("Trade 1:", signal_1)
print("Trade 2:", signal_2)
print("Trade 3:", signal_3)

