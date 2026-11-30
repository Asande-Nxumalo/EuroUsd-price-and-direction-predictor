
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model


def forecast_arima_garch(h4_data):

    # Calculate percentage logarithmic returns
    returns = (
        np.log(
            h4_data["close"] /
            h4_data["close"].shift(1)
        ).dropna() * 100
    )

    if len(returns) < 150:
        raise ValueError(
            "Insufficient data for ARIMA-GARCH."
        )

    # Step 1: Fit ARIMA model
    arima = ARIMA(
        returns,
        order=(1, 0, 1)
    )

    arima_fit = arima.fit()

    # Forecast next H4 return
    return_forecast = arima_fit.forecast(
        steps=1
    )

    predicted_return_pct = float(
        return_forecast.iloc[0]
    )

    # Step 2: Calculate ARIMA residuals
    residuals = arima_fit.resid

    # Step 3: Fit GARCH to ARIMA residuals
    garch = arch_model(
        residuals,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        rescale=False
    )

    garch_fit = garch.fit(disp="off")

    # Forecast next H4 variance
    volatility_forecast = garch_fit.forecast(
        horizon=1
    )

    variance = float(
        volatility_forecast.variance.iloc[-1, 0]
    )

    predicted_volatility_pct = np.sqrt(
        max(variance, 0)
    )

    # Convert percentage return to decimal
    predicted_return = (
        predicted_return_pct / 100
    )

    current_price = float(
        h4_data["close"].iloc[-1]
    )

    predicted_price = (
        current_price * np.exp(predicted_return)
    )

    return {
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_volatility_pct":
            predicted_volatility_pct
    }
