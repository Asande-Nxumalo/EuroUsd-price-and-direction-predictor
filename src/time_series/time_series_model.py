
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model


def forecast_arima(h4_data):

    # Calculate H4 logarithmic returns
    returns = np.log(
        h4_data["close"] / h4_data["close"].shift(1)
    ).dropna()

    if len(returns) < 100:
        raise ValueError("Insufficient data for ARIMA.")

    # Fit ARIMA model
    model = ARIMA(
        returns,
        order=(1, 0, 1)
    )

    fitted_model = model.fit()

    # Forecast next H4 return
    forecast = fitted_model.forecast(steps=1)

    predicted_return = float(forecast.iloc[0])

    # Convert return forecast into predicted price
    current_price = float(h4_data["close"].iloc[-1])

    predicted_price = (
        current_price * np.exp(predicted_return)
    )

    return {
        "predicted_return": predicted_return,
        "predicted_price": predicted_price
    }


def forecast_garch(h4_data):

    # Calculate percentage logarithmic returns
    returns = (
        np.log(
            h4_data["close"] /
            h4_data["close"].shift(1)
        ).dropna() * 100
    )

    if len(returns) < 100:
        raise ValueError("Insufficient data for GARCH.")

    # Fit GARCH(1,1)
    model = arch_model(
        returns,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        rescale=False
    )

    fitted_model = model.fit(disp="off")

    # Forecast next H4 volatility
    forecast = fitted_model.forecast(horizon=1)

    variance = float(
        forecast.variance.iloc[-1, 0]
    )

    volatility = np.sqrt(variance)

    return {
        "forecast_volatility_pct": volatility
    }
