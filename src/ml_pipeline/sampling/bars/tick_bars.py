import numpy as np
import pandas as pd

from .base import BaseBar


class TickBars(BaseBar):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def generate_bars(self, data: pd.DataFrame) -> pd.DataFrame:
        tick_index: np.ndarray = np.arange(len(data))
        bar_ids = (tick_index / self.threshold).astype(int)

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
