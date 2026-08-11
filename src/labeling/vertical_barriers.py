import pandas as pd


def vertical_barriers_events(
    data: pd.DataFrame,
    tEvents: pd.DatetimeIndex,
    numDays: int = 1,
) -> pd.Series:
    """
    Get the vertical barrier timestamps (t1) for each event.

    Finds the next available timestamp in `data` that is at least
    `numDays` after each event — without requiring a close price series.

    Parameters
    ----------
    data : pd.DataFrame
        OHLCV DataFrame indexed by timestamps.
    tEvents : pd.DatetimeIndex
        Timestamps of events (e.g. output of CUSUM filter).
    numDays : int, optional
        Number of days forward to set the vertical barrier. Default is 1.

    Returns
    -------
    pd.Series
        Indexed by tEvents, values are the vertical barrier timestamps (t1).
        Events with no future bar within the data are dropped.
    """
    t1 = data.index.searchsorted(tEvents + pd.Timedelta(days=numDays))
    t1 = t1[t1 < len(data)]
    return pd.Series(data.index[t1], index=tEvents[: len(t1)])
