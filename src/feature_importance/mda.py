from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from cross_validation.purged_kfold import PurgedKFold

from .base import FeatureImportance


class MeanDecreaseAccuracy(FeatureImportance):
    """
    Mean Decrease in Accuracy (MDA) feature importance.

    Permutation-based importance that measures how much model performance
    decreases when each feature is randomly shuffled on out-of-sample data.
    Uses purged k-fold cross-validation to avoid look-ahead bias.

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> clf = RandomForestClassifier()
        >>> mda = MeanDecreaseAccuracy(clf, cv=5, scoring='neg_log_loss')
        >>> importance = mda.calculate(X_train, y_train, sample_weight, t1, pctEmbargo=0.01)
    """

    def __init__(
        self,
        clf,
        cv: int,
        scoring: Literal["neg_log_loss", "accuracy"] = "neg_log_loss",
        pctEmbargo: float = 0.0,
    ):
        """
        Initialize MeanDecreaseAccuracy.

        Args:
            clf: Classifier with fit, predict, and predict_proba methods
            cv: Number of cross-validation folds
            scoring: Scoring method ('neg_log_loss' or 'accuracy')
            pctEmbargo: Embargo period as fraction of data (default 0.0)
        """
        if scoring not in ["neg_log_loss", "accuracy"]:
            raise ValueError(f"Invalid scoring method: {scoring}")
        self.clf = clf
        self.cv = cv
        self.scoring = scoring
        self.pctEmbargo = pctEmbargo

    def calculate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: pd.Series,
        t1: pd.Series,
    ) -> pd.DataFrame:
        """
        Calculate mean decrease in accuracy.

        Args:
            X: Feature matrix
            y: Target variable
            sample_weight: Sample weights
            t1: End times (for purged cross-validation)

        Returns:
            DataFrame with columns ['mean', 'std'] for each feature
        """
        cvGen = PurgedKFold(n_splits=self.cv, t1=t1, pctEmbargo=self.pctEmbargo)
        baseline_score = pd.Series(dtype=np.float64)
        feature_permuted_scores = pd.DataFrame(columns=X.columns)

        for i, (train, test) in enumerate(cvGen.split(X=X)):
            X_train, y_train, w_train = (
                X.iloc[train, :],
                y.iloc[train],
                sample_weight.iloc[train],
            )
            X_test, y_test, w_test = (
                X.iloc[test, :],
                y.iloc[test],
                sample_weight.iloc[test],
            )
            fit = self.clf.fit(X=X_train, y=y_train, sample_weight=w_train.values)

            # Baseline score on unmodified test set
            if self.scoring == "neg_log_loss":
                prob = fit.predict_proba(X_test)
                baseline_score.loc[i] = -log_loss(
                    y_test, prob, sample_weight=w_test.values, labels=self.clf.classes_
                )
            else:
                pred = fit.predict(X_test)
                baseline_score.loc[i] = accuracy_score(
                    y_test, pred, sample_weight=w_test.values
                )

            # Score after permuting each feature
            for j in X.columns:
                X_permuted = X_test.copy(deep=True)
                shuffled_col = X_permuted[j].values.copy()
                np.random.shuffle(shuffled_col)
                X_permuted[j] = shuffled_col

                if self.scoring == "neg_log_loss":
                    prob = fit.predict_proba(X_permuted)
                    feature_permuted_scores.loc[i, j] = -log_loss(
                        y_test,
                        prob,
                        sample_weight=w_test.values,
                        labels=self.clf.classes_,
                    )
                else:
                    pred = fit.predict(X_permuted)
                    feature_permuted_scores.loc[i, j] = accuracy_score(
                        y_test, pred, sample_weight=w_test.values
                    )

        # Calculate importance: decrease in score when feature is permuted
        importance = (-feature_permuted_scores).add(baseline_score, axis=0)
        if self.scoring == "neg_log_loss":
            importance = importance / -feature_permuted_scores
        else:
            importance = importance / (1.0 - feature_permuted_scores)

        importance = pd.concat(
            {
                "mean": importance.mean(),
                "std": importance.std() * importance.shape[0] ** -0.5,
            },
            axis=1,
        )
        return importance
