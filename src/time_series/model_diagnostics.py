
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch
)
from scipy.stats import jarque_bera

from data_collection import collect_data


def prepare_returns():

    hourly = collect_data().sort_index()

    h4 = hourly.resample(
        "4h",
        label="right",
        closed="left"
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        observations=("open", "count")
    )

    h4 = h4[h4["observations"] == 4].copy()

    returns = (
        np.log(
            h4["close"] / h4["close"].shift(1)
        ).dropna() * 100
    )

    return returns


def run_diagnostics():

    returns = prepare_returns()

    if len(returns) < 150:
        raise ValueError("Insufficient data for diagnostics.")

    # Fit baseline ARIMA model
    model = ARIMA(
        returns,
        order=(1, 0, 1)
    )

    fitted = model.fit()

    residuals = fitted.resid

    # 1. Stationarity test
    adf_result = adfuller(returns)

    # 2. Residual autocorrelation
    ljung_box = acorr_ljungbox(
        residuals,
        lags=[10],
        return_df=True
    )

    # 3. ARCH effects
    arch_result = het_arch(
        residuals,
        nlags=10
    )

    # 4. Normality test
    jb_result = jarque_bera(residuals)

    print("\nEUR/USD MODEL DIAGNOSTICS")
    print("=" * 45)

    print("\nADF STATIONARITY TEST")

    print("ADF statistic:", round(adf_result[0], 5))
    print("P-value:", round(adf_result[1], 5))

    print("\nLJUNG-BOX TEST")

    print("P-value:", round(
        ljung_box["lb_pvalue"].iloc[0], 5
    ))

    print("\nARCH EFFECT TEST")

    print("ARCH statistic:", round(arch_result[0], 5))
    print("P-value:", round(arch_result[1], 5))

    print("\nJARQUE-BERA NORMALITY TEST")

    print("Statistic:", round(jb_result.statistic, 5))
    print("P-value:", round(jb_result.pvalue, 5))

    print("\nINTERPRETATION")

    print(
        "ADF:",
        "Stationary evidence"
        if adf_result[1] < 0.05
        else "Insufficient evidence of stationarity"
    )

    print(
        "Ljung-Box:",
        "Residual autocorrelation detected"
        if ljung_box["lb_pvalue"].iloc[0] < 0.05
        else "No significant residual autocorrelation detected"
    )

    print(
        "ARCH:",
        "Evidence of ARCH effects"
        if arch_result[1] < 0.05
        else "No significant ARCH effects detected"
    )

    print(
        "Jarque-Bera:",
        "Residuals depart from normality"
        if jb_result.pvalue < 0.05
        else "No significant departure from normality detected"
    )


if __name__ == "__main__":
    run_diagnostics()
