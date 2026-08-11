import numpy as np
import pandas as pd

from .base import BaseBar


class VolumeBars(BaseBar):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def generate_bars(self, data: pd.DataFrame) -> pd.DataFrame:
        volume: np.ndarray = data["volume"].to_numpy(dtype=float)
        cum_volume = np.cumsum(volume)

        bar_ids = (cum_volume / self.threshold).astype(int)

        df = data.assign(_bar_id=bar_ids)

        bars = (
            df.groupby("_bar_id", sort=False)
            .agg(
                timestamp=("timestamp", "first"),
                open=("price", "first"),
                high=("price", "max"),
                low=("price", "min"),
                close=("price", "last"),
                volume=("volume", "sum"),
                num_ticks=("price", "count"),
            )
            .reset_index(drop=True)
            .set_index("timestamp")
        )

        return bars
