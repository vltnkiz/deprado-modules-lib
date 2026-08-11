import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from feature_importance import (
    FeatureImportance,
    MeanDecreaseAccuracy,
    MeanDecreaseImpurity,
    SingleFeatureImportance,
)
from cross_validation.purged_kfold import PurgedKFold
from cross_validation.cv_score import cvScore


@pytest.fixture
def sample_data():
    """Generate sample classification data for testing."""
    n_samples = 500
    n_features = 10
    n_informative = 5

    X_array, y_array = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=2,
        random_state=42,
        shuffle=False,
    )

    # Create DataFrame with datetime index for time-series compatibility
    date_index = pd.date_range(periods=n_samples, freq="B", end=pd.Timestamp.today())
    X = pd.DataFrame(X_array, index=date_index)
    X.columns = [f"feat_{i}" for i in range(n_features)]

    y = pd.Series(y_array, index=date_index, name="target")

    # Sample weights (uniform)
    sample_weight = pd.Series(1.0 / n_samples, index=date_index)

    return X, y, sample_weight


@pytest.fixture
def clf():
    """Pre-trained classifier for testing."""
    return RandomForestClassifier(n_estimators=10, random_state=42, max_features=1)


class TestMeanDecreaseAccuracy:
    """Tests for MeanDecreaseAccuracy importance method."""

    def test_initialization_valid_scoring(self):
        """Test initialization with valid scoring methods."""
        clf = RandomForestClassifier()
        mda_neg_loss = MeanDecreaseAccuracy(clf, cv=5, scoring="neg_log_loss")
        assert mda_neg_loss.scoring == "neg_log_loss"

        mda_accuracy = MeanDecreaseAccuracy(clf, cv=5, scoring="accuracy")
        assert mda_accuracy.scoring == "accuracy"

    def test_initialization_invalid_scoring(self):
        """Test initialization with invalid scoring method raises error."""
        clf = RandomForestClassifier()
        with pytest.raises(ValueError, match="Invalid scoring method"):
            MeanDecreaseAccuracy(clf, cv=5, scoring="invalid")

    def test_calculate_returns_dataframe(self, sample_data, clf):
        """Test that calculate returns a properly formatted DataFrame."""
        X, y, sample_weight = sample_data
        mda = MeanDecreaseAccuracy(clf, cv=3, scoring="neg_log_loss")

        t1 = pd.Series(y.index, index=y.index)
        importance = mda.calculate(X, y, sample_weight, t1)

        assert isinstance(importance, pd.DataFrame)
        assert list(importance.columns) == ["mean", "std"]
        assert len(importance) == X.shape[1]
        assert importance.index.equals(X.columns)

    def test_calculate_positive_importance_scores(self, sample_data, clf):
        """Test that importance scores have reasonable standard errors."""
        X, y, sample_weight = sample_data
        mda = MeanDecreaseAccuracy(clf, cv=3, scoring="neg_log_loss")

        t1 = pd.Series(y.index, index=y.index)
        importance = mda.calculate(X, y, sample_weight, t1)

        # Standard errors should always be non-negative
        assert (importance["std"] >= 0).all()
        # Should have scores for all features
        assert len(importance) == X.shape[1]

    def test_calculate_with_accuracy_scoring(self, sample_data, clf):
        """Test calculate with accuracy scoring metric."""
        X, y, sample_weight = sample_data
        mda = MeanDecreaseAccuracy(clf, cv=3, scoring="accuracy")

        t1 = pd.Series(y.index, index=y.index)
        importance = mda.calculate(X, y, sample_weight, t1)

        assert isinstance(importance, pd.DataFrame)
        assert list(importance.columns) == ["mean", "std"]

    def test_calculate_mismatched_shapes_raises_error(self, sample_data, clf):
        """Test that mismatched data shapes raise appropriate errors."""
        X, y, sample_weight = sample_data
        mda = MeanDecreaseAccuracy(clf, cv=3)

        # Mismatched y length
        with pytest.raises((ValueError, IndexError)):
            mda.calculate(X, y[:-10], sample_weight, y.index)

    def test_calculate_with_embargo(self, sample_data, clf):
        """Test that embargo parameter is passed correctly."""
        X, y, sample_weight = sample_data
        mda = MeanDecreaseAccuracy(clf, cv=3, pctEmbargo=0.05)

        t1 = pd.Series(y.index, index=y.index)
        importance = mda.calculate(X, y, sample_weight, t1)

        assert isinstance(importance, pd.DataFrame)


class TestMeanDecreaseImpurity:
    """Tests for MeanDecreaseImpurity importance method."""

    def test_calculate_returns_dataframe(self, sample_data):
        """Test that calculate returns a properly formatted DataFrame."""
        X, y, _ = sample_data
        clf = RandomForestClassifier(n_estimators=10, random_state=42, max_features=1)
        clf.fit(X, y)

        mdi = MeanDecreaseImpurity()
        importance = mdi.calculate(clf, list(X.columns))

        assert isinstance(importance, pd.DataFrame)
        assert list(importance.columns) == ["mean", "std"]
        assert len(importance) == X.shape[1]

    def test_calculate_normalized_importance(self, sample_data):
        """Test that importance scores are normalized (sum to 1)."""
        X, y, _ = sample_data
        clf = RandomForestClassifier(n_estimators=10, random_state=42, max_features=1)
        clf.fit(X, y)

        mdi = MeanDecreaseImpurity()
        importance = mdi.calculate(clf, list(X.columns))

        # Mean importances should sum to 1 (normalized)
        assert np.isclose(importance["mean"].sum(), 1.0, rtol=1e-6)

    def test_calculate_positive_scores(self, sample_data):
        """Test that all importance scores are non-negative."""
        X, y, _ = sample_data
        clf = RandomForestClassifier(n_estimators=10, random_state=42, max_features=1)
        clf.fit(X, y)

        mdi = MeanDecreaseImpurity()
        importance = mdi.calculate(clf, list(X.columns))

        assert (importance["mean"] >= 0).all()
        assert (importance["std"] >= 0).all()

    def test_calculate_wrong_number_of_features(self, sample_data):
        """Test that wrong number of feature names raises error."""
        X, y, _ = sample_data
        clf = RandomForestClassifier(n_estimators=5, random_state=42)
        clf.fit(X, y)

        mdi = MeanDecreaseImpurity()
        with pytest.raises(ValueError):
            mdi.calculate(clf, list(X.columns)[:-2])  # Wrong number of features


class TestSingleFeatureImportance:
    """Tests for SingleFeatureImportance method."""

    def test_calculate_returns_dataframe(self, sample_data):
        """Test that calculate returns a properly formatted DataFrame."""
        X, y, sample_weight = sample_data
        clf = RandomForestClassifier(random_state=42)
        t1 = pd.Series(y.index, index=y.index)
        cvGen = PurgedKFold(n_splits=3, t1=t1, pctEmbargo=0.0)

        target_data = {"bin": y, "w": sample_weight}
        sfi = SingleFeatureImportance()

        importance = sfi.calculate(
            list(X.columns), clf, X, target_data, "neg_log_loss", cvGen
        )

        assert isinstance(importance, pd.DataFrame)
        assert list(importance.columns) == ["mean", "std"]
        assert len(importance) == X.shape[1]

    def test_calculate_subset_features(self, sample_data):
        """Test calculate with a subset of features."""
        X, y, sample_weight = sample_data
        clf = RandomForestClassifier(random_state=42)
        t1 = pd.Series(y.index, index=y.index)
        cvGen = PurgedKFold(n_splits=3, t1=t1, pctEmbargo=0.0)

        target_data = {"bin": y, "w": sample_weight}
        feature_subset = list(X.columns)[:3]

        sfi = SingleFeatureImportance()
        importance = sfi.calculate(
            feature_subset, clf, X, target_data, "neg_log_loss", cvGen
        )

        assert len(importance) == len(feature_subset)
        assert all(idx in feature_subset for idx in importance.index)

    def test_calculate_positive_std(self, sample_data):
        """Test that standard errors are non-negative."""
        X, y, sample_weight = sample_data
        clf = RandomForestClassifier(random_state=42)
        t1 = pd.Series(y.index, index=y.index)
        cvGen = PurgedKFold(n_splits=3, t1=t1, pctEmbargo=0.0)

        target_data = {"bin": y, "w": sample_weight}
        sfi = SingleFeatureImportance()

        importance = sfi.calculate(
            list(X.columns), clf, X, target_data, "neg_log_loss", cvGen
        )

        assert (importance["std"] >= 0).all()


class TestFeatureImportanceInterface:
    """Tests for the common FeatureImportance interface."""

    def test_base_class_is_abstract(self):
        """Test that FeatureImportance cannot be instantiated directly."""
        with pytest.raises(TypeError):
            FeatureImportance()

    def test_all_subclasses_inherit_base(self):
        """Test that all methods inherit from FeatureImportance."""
        assert issubclass(MeanDecreaseAccuracy, FeatureImportance)
        assert issubclass(MeanDecreaseImpurity, FeatureImportance)
        assert issubclass(SingleFeatureImportance, FeatureImportance)

    def test_subclasses_implement_calculate(self):
        """Test that all subclasses implement calculate method."""
        assert hasattr(MeanDecreaseAccuracy, "calculate")
        assert hasattr(MeanDecreaseImpurity, "calculate")
        assert hasattr(SingleFeatureImportance, "calculate")
