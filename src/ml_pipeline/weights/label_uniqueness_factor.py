import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def num_common_events(
    close_idx: pd.DatetimeIndex,
    t1: pd.Series,
    molecule: pd.DatetimeIndex,
    histogram: bool = False,
) -> pd.Series:
    """
    Compute the number of concurrent events per bar.

    Parameters
    ----------
    close_idx : pd.DatetimeIndex
        Index of the close price series.
    t1 : pd.Series
        End timestamps for each event, indexed by start timestamps.
        NaT = event still open.
    molecule : pd.DatetimeIndex
        Event timestamps to compute concurrent counts for.
    histogram : bool, optional
        If True, plot the uniqueness bins. Default is False.

    Returns
    -------
    pd.Series
        Number of concurrent events indexed by bar timestamp.
    """
    t1 = t1.fillna(close_idx[-1])
    t1 = t1[t1 >= molecule[0]]

    t1_molecule_max = t1.reindex(molecule).dropna().max()
    t1 = t1.loc[:t1_molecule_max]

    iloc = close_idx.searchsorted(np.array([t1.index[0], t1.max()]))
    upper = min(iloc[1] + 1, len(close_idx))
    count = pd.Series(0.0, index=close_idx[iloc[0] : upper])

    for t_in, t_out in t1.items():
        count.loc[t_in:t_out] += 1.0

    if histogram:
        bins = avg_label_uniqueness(t1, count, molecule)
        bins.plot(title="Label Uniqueness")
        plt.show()

    return count.loc[molecule[0] : t1_molecule_max]


def avg_label_uniqueness(
    t1: pd.Series,
    num_co_events: pd.Series,
    molecule: pd.DatetimeIndex,
) -> pd.Series:
    """
    Derive average uniqueness over each event's lifespan.

    Parameters
    ----------
    t1 : pd.Series
        End timestamps for each event, indexed by start timestamps.
    num_co_events : pd.Series
        Concurrent event counts per bar (output of num_common_events).
    molecule : pd.DatetimeIndex
        Event timestamps to compute uniqueness for.

    Returns
    -------
    pd.Series
        Average uniqueness weight per event (between 0 and 1).
    """
    wght = pd.Series(index=molecule, dtype=float)
    for t_in, t_out in t1.loc[wght.index].items():
        wght.at[t_in] = (1.0 / num_co_events.loc[t_in:t_out]).mean()
    return wght
