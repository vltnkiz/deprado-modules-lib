import numpy as np
import pandas as pd

from .base import BaseBar


class TickImbalanceBars(BaseBar):
    def __init__(self, initial_expected_ticks: int = 100, ewma_window: int = 10):
        self.initial_expected_ticks = initial_expected_ticks
        self.ewma_window = ewma_window

    @staticmethod
    def _tick_rule(prices: np.ndarray) -> np.ndarray:
        delta = np.diff(prices, prepend=prices[0])
        b = pd.Series(np.sign(delta)).replace(0, np.nan)
        b.iloc[0] = 1
        return b.ffill().to_numpy(dtype=float)

    def generate_bars(self, data: pd.DataFrame) -> pd.DataFrame:
        prices: np.ndarray = data["price"].to_numpy(dtype=float)
        volumes: np.ndarray = data["volume"].to_numpy(dtype=float)
        timestamps: np.ndarray = data["timestamp"].to_numpy()

        b = self._tick_rule(prices)

        alpha = 2.0 / (self.ewma_window + 1)

        exp_ticks = float(self.initial_expected_ticks)
        prob_up = 0.5
        threshold = exp_ticks * abs(2 * prob_up - 1)

        if threshold == 0.0:
            threshold = exp_ticks

        bars: list[dict] = []
        bar_start = 0
        theta = 0.0
        num_ticks = 0
        num_up = 0

        for i in range(len(prices)):
            theta += b[i]
            num_ticks += 1
            num_up += int(b[i] == 1)

            if abs(theta) >= threshold:
                bars.append(
                    {
                        "timestamp": timestamps[bar_start],
                        "open": prices[bar_start],
                        "high": prices[bar_start : i + 1].max(),
                        "low": prices[bar_start : i + 1].min(),
                        "close": prices[i],
                        "volume": volumes[bar_start : i + 1].sum(),
                        "num_ticks": num_ticks,
                        "theta": theta,
                    }
                )

                exp_ticks = alpha * num_ticks + (1 - alpha) * exp_ticks
                prob_up = alpha * (num_up / num_ticks) + (1 - alpha) * prob_up
                threshold = exp_ticks * abs(2 * prob_up - 1)

                if threshold == 0.0:
                    threshold = exp_ticks

                bar_start = i + 1
                theta = 0.0
                num_ticks = 0
                num_up = 0

        if bar_start < len(prices):
            bars.append(
                {
                    "timestamp": timestamps[bar_start],
                    "open": prices[bar_start],
                    "high": prices[bar_start:].max(),
                    "low": prices[bar_start:].min(),
                    "close": prices[-1],
                    "volume": volumes[bar_start:].sum(),
                    "num_ticks": num_ticks,
                    "theta": theta,
                }
            )

        return pd.DataFrame(bars).set_index("timestamp")
