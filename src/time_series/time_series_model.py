
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

from time_series_data import (
    prepare_h4_data,
    calculate_returns
)


def forecast_arima(h4_data):

    returns = calculate_returns(h4_data)

    if len(returns) < 100:
        raise ValueError("Insufficient data for ARIMA.")

    model = ARIMA(
        returns,
        order=(1, 0, 1)
    )

    fitted_model = model.fit()

    forecast = fitted_model.forecast(steps=1)

    predicted_return = float(forecast.iloc[0])

    current_price = float(h4_data["close"].iloc[-1])

    predicted_price = (
        current_price * np.exp(predicted_return)
    )

    return {
        "predicted_return": predicted_return,
        "predicted_price": predicted_price
    }


def forecast_garch(h4_data):

    returns = calculate_returns(h4_data) * 100

    if len(returns) < 100:
        raise ValueError("Insufficient data for GARCH.")

    model = arch_model(
        returns,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        rescale=False
    )

    fitted_model = model.fit(disp="off")

    forecast = fitted_model.forecast(horizon=1)

    variance = float(
        forecast.variance.iloc[-1, 0]
    )

    volatility = np.sqrt(variance)

    return {
        "forecast_volatility_pct": volatility
    }


if __name__ == "__main__":

    h4 = prepare_h4_data()

    arima_result = forecast_arima(h4)

    garch_result = forecast_garch(h4)

    print("\nARIMA FORECAST")
    print("Predicted return:",
          arima_result["predicted_return"])

    print("Predicted price:",
          round(arima_result["predicted_price"], 5))

    print("\nGARCH FORECAST")
    print("Forecast volatility (%):",
          garch_result["forecast_volatility_pct"])
