import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def getWeights_FFD(d, thresh=1e-5):
    w, k = [1.0], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thresh:
            break
        w.append(w_)
        k += 1
    w = np.array(w[::-1]).reshape(-1, 1)
    return w


def fracdiff_FFD(series, d, thresh=1e-5) -> pd.DataFrame:
    w = getWeights_FFD(d=d, thresh=thresh)
    width = len(w) - 1

    df = {}
    for name in series.columns:
        seriesF = series[[name]].ffill().dropna()
        df_dict = {}
        for iloc1 in range(width, seriesF.shape[0]):
            loc0, loc1 = seriesF.index[iloc1 - width], seriesF.index[iloc1]
            if not np.isfinite(series.loc[loc1, name]):
                continue
            df_dict[loc1] = np.dot(w.T, seriesF.loc[loc0:loc1])[0, 0]
        df[name] = pd.Series(df_dict, dtype=float)
    df = pd.concat(df, axis=1)
    return df


def find_optimal_d(
    series: pd.Series,
    d_max: float = 1.0,
    d_step: float = 0.1,
    adf_threshold: float = 0.05,
) -> float:
    """Find minimum d where fracdiff(series, d) passes ADF test.

    Sweeps from d=0 to d_max in d_step increments and returns the minimum d
    value where the fractionally differenced series passes the ADF test.

    Args:
        series: 1D pandas Series to analyze.
        d_max: Maximum differencing parameter to test (default: 1.0).
        d_step: Increment between tested d values (default: 0.1).
        adf_threshold: P-value threshold for ADF test (default: 0.05).

    Returns:
        Minimum d where fracdiff(series, d) passes ADF test (p-value <= adf_threshold).

    Raises:
        ValueError: If input is not a 1D Series, is empty, has < 10 samples,
                   or if no d value passes ADF test.
    """
    if not isinstance(series, pd.Series):
        raise ValueError("Input must be a pandas Series")

    if series.ndim != 1:
        raise ValueError("Series must be 1D")

    if series.empty:
        raise ValueError("Series cannot be empty")

    if len(series) < 10:
        raise ValueError("Series must have at least 10 samples")

    clean_series = series.dropna().values

    d_values = np.arange(0, d_max + d_step / 2, d_step)
    max_d_p_value = None

    for d in d_values:
        if d == 0:
            diff_series = clean_series
        else:
            col_name = series.name or "value"
            df_input = pd.DataFrame({col_name: series})
            try:
                df_result = fracdiff_FFD(df_input, d=d)
                diff_series = df_result[col_name].dropna().values
            except Exception:
                continue

        if len(diff_series) < 2:
            continue

        try:
            adf_stat, p_value, _, _, _, _ = adfuller(diff_series, autolag="AIC")
            max_d_p_value = p_value
            if p_value <= adf_threshold:
                return float(d)
        except Exception:
            continue

    if max_d_p_value is None:
        adf_stat, p_value, _, _, _, _ = adfuller(clean_series, autolag="AIC")
        max_d_p_value = p_value

    raise ValueError(
        f"No value of d in range [0, {d_max}] passes ADF test (adf_threshold={adf_threshold}). "
        f"P-value at d={d_values[-1]:.3f}: {max_d_p_value:.6f}"
    )
