from abc import ABC, abstractmethod

import pandas as pd


class FeatureImportance(ABC):
    """Base class for feature importance calculation methods."""

    @abstractmethod
    def calculate(self) -> pd.DataFrame:
        """
        Calculate feature importance.

        Returns:
            DataFrame with columns ['mean', 'std'] containing importance scores
            and standard errors for each feature.
        """
        pass
