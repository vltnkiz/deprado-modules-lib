import numpy as np
import pandas as pd


def cusum_filter(data: pd.DataFrame, threshold: float) -> pd.DatetimeIndex:
    close: np.ndarray = data["close"].to_numpy(dtype=float)
    index = data.index

    log_returns = np.diff(np.log(close), prepend=np.log(close[0]))

    events: list = []
    s_up = 0.0
    s_down = 0.0

    for i in range(1, len(log_returns)):
        s_up = max(0.0, s_up + log_returns[i])
        s_down = min(0.0, s_down + log_returns[i])

        if s_up >= threshold:
            s_up = 0.0
            events.append(index[i])

        elif s_down <= -threshold:
            s_down = 0.0
            events.append(index[i])

    return pd.DatetimeIndex(events)
