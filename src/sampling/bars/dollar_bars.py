import numpy as np
import pandas as pd

from .base import BaseBar


class DollarBars(BaseBar):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def generate_bars(self, data: pd.DataFrame) -> pd.DataFrame:
        price: np.ndarray = data["price"].to_numpy(dtype=float)
        volume: np.ndarray = data["volume"].to_numpy(dtype=float)
        dollar: np.ndarray = price * volume
        cum_dollar = np.cumsum(dollar)

        bar_ids = (cum_dollar / self.threshold).astype(int)

        df = data.assign(_bar_id=bar_ids, _dollar=dollar)

        bars = (
            df.groupby("_bar_id", sort=False)
            .agg(
                timestamp=("timestamp", "first"),
                open=("price", "first"),
                high=("price", "max"),
                low=("price", "min"),
                close=("price", "last"),
                volume=("volume", "sum"),
                dollar_volume=("_dollar", "sum"),
                num_ticks=("price", "count"),
            )
            .reset_index(drop=True)
            .set_index("timestamp")
        )

        return bars
