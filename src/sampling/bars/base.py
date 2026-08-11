from abc import ABC, abstractmethod

import pandas as pd


class BaseBar(ABC):
    @abstractmethod
    def generate_bars(self, data: pd.DataFrame) -> pd.DataFrame:
        pass
