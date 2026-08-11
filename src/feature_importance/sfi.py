import pandas as pd
from typing import List

from cross_validation.cv_score import cvScore
from .base import FeatureImportance


class SingleFeatureImportance(FeatureImportance):
    """
    Single Feature Importance (SFI).

    Estimates feature importance by training a model on each feature individually
    and measuring cross-validated performance. Useful for univariate analysis and
    identifying features with direct predictive power.

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> clf = RandomForestClassifier()
        >>> sfi = SingleFeatureImportance()
        >>> importance = sfi.calculate(feature_names, clf, X_train, target_data, scoring, cv_gen)
    """

    def calculate(
        self,
        feature_names: List[str],
        clf,
        X: pd.DataFrame,
        target_data: dict,
        scoring: str,
        cv_gen,
    ) -> pd.DataFrame:
        """
        Calculate single feature importance scores.

        Args:
            feature_names: List of feature names to evaluate
            clf: Classifier with fit, predict, and predict_proba methods
            X: Feature matrix
            target_data: Dictionary with 'bin' (target) and 'w' (weights) keys
            scoring: Scoring metric to use ('neg_log_loss' or 'accuracy')
            cv_gen: Cross-validation generator (e.g., PurgedKFold instance)

        Returns:
            DataFrame with columns ['mean', 'std'] for each feature
        """
        imp = pd.DataFrame(columns=["mean", "std"])

        for feature_name in feature_names:
            cv_scores = cvScore(
                clf,
                X=X[[feature_name]],
                y=target_data["bin"],
                sample_weight=target_data["w"],
                scoring=scoring,
                cvGen=cv_gen,
            )
            imp.loc[feature_name, "mean"] = cv_scores.mean()
            imp.loc[feature_name, "std"] = cv_scores.std() * cv_scores.shape[0] ** -0.5

        return imp

