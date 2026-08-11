import numpy as np
import pandas as pd


def meta_labels(events: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """
    Label events based on first barrier touched (de Prado AFML Ch.3).

    Without side (primary model):
        1  → PT hit (price moved up enough)
       -1  → SL hit (price moved down enough)
        0  → vertical barrier hit (no strong move)

    With side (meta-labeling):
        1  → trade was profitable  (PT hit on long, SL hit on short)
        0  → trade was not profitable

    Parameters
    ----------
    events : pd.DataFrame
        Output of getTripleBarrierEvents — columns: t1, trgt [, side]
    close : pd.Series
        Full close price series.

    Returns
    -------
    pd.DataFrame
        Columns: ret (return at barrier), bin (label)
    """
    events_ = events.dropna(subset=["t1"])

    t1_index = pd.DatetimeIndex(events_["t1"])
    px_index = events_.index.union(t1_index).drop_duplicates()
    px = close.reindex(px_index, method="bfill")

    px_t1: np.ndarray = px.loc[t1_index].to_numpy(dtype=float)
    px_event: np.ndarray = px.loc[events_.index].to_numpy(dtype=float)

    out = pd.DataFrame(index=events_.index)
    out["ret"] = px_t1 / px_event - 1

    if "side" in events_.columns:
        out["ret"] *= events_["side"].to_numpy(dtype=float)
        out["bin"] = (out["ret"] > 0).astype(int)
    else:
        out["bin"] = np.sign(out["ret"])

    return out
