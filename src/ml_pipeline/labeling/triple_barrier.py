from typing import cast

import pandas as pd


def apply_pt_sl_on_t1(close, events, ptSl):
    """
    Scan the price path for each event and record the first time
    the profit-take (pt) or stop-loss (sl) barrier is touched.

    Parameters
    ----------
    close : pd.Series
        Full close price series indexed by timestamps.
    events : pd.DataFrame
        Columns: ['t1', 'trgt', 'side'].
        - t1   : vertical barrier timestamp (NaT = no expiry)
        - trgt : target return magnitude
        - side : +1 long / -1 short
    ptSl : list[float]
        [pt, sl] multipliers on trgt to set barrier width.

    Returns
    -------
    pd.DataFrame
        Same index as events, columns ['t1', 'pt', 'sl']:
        timestamps of first touch per barrier (NaT if not touched).
    """
    out = events[["t1"]].copy(deep=True)
    pt = ptSl[0] * events["trgt"]
    sl = ptSl[1] * events["trgt"]

    for loc, t1 in events["t1"].dropna().items():
        df0 = close[loc:t1]
        df0 = (df0 / close[loc] - 1) * events.at[loc, "side"]

        out.loc[loc, "sl"] = df0[df0 < -sl.loc[loc]].index.min()
        out.loc[loc, "pt"] = df0[df0 > pt.loc[loc]].index.min()

    return out


def triple_barrier_events(
    close: pd.Series,
    tEvents: pd.DatetimeIndex,
    ptSl: list[float],
    trgt: pd.Series,
    minRet: float,
    t1: pd.Series | bool = False,
    side: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Triple-barrier labeling — build the events table (de Prado AFML Ch.3).

    For each candidate event in tEvents, determines when the price path
    first hits the profit-take, stop-loss, or vertical (time) barrier.

    Parameters
    ----------
    close : pd.Series
        Full close price series indexed by timestamps.
    tEvents : pd.DatetimeIndex
        Candidate event timestamps (e.g. output of CUSUM filter).
    ptSl : list[float]
        [pt, sl] multipliers on trgt.
        e.g. [1.0, 1.0] → symmetric barriers, [2.0, 1.0] → wider pt.
    trgt : pd.Series
        Target return magnitude per event (e.g. daily volatility).
    minRet : float
        Minimum trgt value to keep an event. Events below are dropped.
    t1 : pd.Series or False, optional
        Vertical barrier — latest allowed exit timestamp per event.
        False means no vertical barrier (default).
    side : pd.Series or None, optional
        Trade direction (+1 long, -1 short) for meta-labeling.
        None assumes long-only with symmetric barriers (default).

    Returns
    -------
    pd.DataFrame
        Indexed by event timestamp, columns:
        - 't1'   : timestamp of first barrier touched
        - 'trgt' : target return used
        - 'side' : direction (only if side was provided)

    Examples
    --------
    >>> events = getTripleBarrierEvents(
    ...     close=close,
    ...     tEvents=cusum_events,
    ...     ptSl=[1.0, 1.0],
    ...     trgt=daily_vol,
    ...     minRet=0.01,
    ...     t1=vertical_barriers,
    ... )
    """
    trgt = trgt.reindex(tEvents)
    trgt = trgt[trgt > minRet]

    t1_: pd.Series = (
        pd.Series(pd.NaT, index=tEvents) if t1 is False else cast(pd.Series, t1)
    )

    if side is None:
        side_ = pd.Series(1.0, index=trgt.index)
        ptSl_ = [ptSl[0], ptSl[0]]
    else:
        side_ = side.loc[trgt.index]
        ptSl_ = ptSl[:2]

    events = pd.concat(
        [t1_.rename("t1"), trgt.rename("trgt"), side_.rename("side")],
        axis=1,
    ).dropna(subset=["trgt"])

    df0 = apply_pt_sl_on_t1(close, events, ptSl_)
    events["t1"] = df0.dropna(how="all").min(axis=1)

    if side is None:
        events = events.drop("side", axis=1)

    return events
