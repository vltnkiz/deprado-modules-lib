import numpy as np
import pandas as pd


def time_decay_weights(index, decay: float = 1.0) -> pd.Series:
    """
    Exponential time decay: w(t) = exp(-decay * (1 - t/T))

    Parameters
    ----------
    index : pd.DatetimeIndex — timestamps of training samples (must be sorted)
    decay : float            — decay strength; 0 = uniform, higher = faster decay

    Returns
    -------
    pd.Series — normalised decay weights in [exp(-decay), 1]
    """
    t = np.arange(len(index), dtype=float)
    T = len(index) - 1
    w = np.exp(-decay * (1 - t / T))
    return pd.Series(w / w.mean(), index=index)
