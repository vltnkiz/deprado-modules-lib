import numpy as np
import pandas as pd
from typing import List

from .base import FeatureImportance


class MeanDecreaseImpurity(FeatureImportance):
    """
    Mean Decrease in Impurity (MDI) feature importance.

    Tree-based importance that aggregates the impurity reduction contribution
    of each feature across all trees in an ensemble model. Works with tree-based
    classifiers like RandomForest or GradientBoosting.

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> clf = RandomForestClassifier()
        >>> clf.fit(X_train, y_train)
        >>> mdi = MeanDecreaseImpurity()
        >>> importance = mdi.calculate(clf, feature_names)
    """

    def calculate(self, fit, feature_names: List[str]) -> pd.DataFrame:
        """
        Calculate mean decrease in impurity.

        Args:
            fit: Fitted tree-based ensemble model with estimators_ attribute
            feature_names: List of feature names corresponding to columns

        Returns:
            DataFrame with columns ['mean', 'std'] normalized by sum of mean importance
        """
        # Extract feature importances from each tree
        importance_dict = {
            i: tree.feature_importances_ for i, tree in enumerate(fit.estimators_)
        }
        importance_df = pd.DataFrame.from_dict(importance_dict, orient="index")
        importance_df.columns = feature_names

        # Replace zeros with NaN (due to max_features=1 constraint in tree training)
        importance_df = importance_df.replace(0, np.nan)

        # Calculate mean and standard error
        imp = pd.concat(
            {
                "mean": importance_df.mean(),
                "std": importance_df.std() * importance_df.shape[0] ** -0.5,
            },
            axis=1,
        )

        # Normalize by sum of mean importances
        imp /= imp["mean"].sum()
        return imp
