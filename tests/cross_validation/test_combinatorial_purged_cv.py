import math

import numpy as np
import pandas as pd
import pytest

from ml_pipeline.cross_validation.combinatorial_purged_cv import CombinatorialPurgedCV


class TestCombinatorialPurgedCV:
    @pytest.fixture
    def setup_data_no_overlap(self):
        """Zero-duration labels - no purging or embargo will occur"""
        n_samples = 100
        X = pd.DataFrame(
            np.random.randn(n_samples, 5), columns=[f"feat_{i}" for i in range(5)]
        )
        starts = pd.date_range("2020-01-01", periods=n_samples, freq="D")
        t1 = pd.Series(starts, index=starts)
        return X, t1

    @pytest.fixture
    def setup_data_with_overlap(self):
        """Labels end 3 days after start - causes purging"""
        n_samples = 20
        X = pd.DataFrame(np.random.randn(n_samples, 2), columns=["a", "b"])
        starts = pd.date_range("2020-01-01", periods=n_samples, freq="D")
        ends = starts + pd.Timedelta(days=3)
        t1 = pd.Series(ends, index=starts)
        return X, t1

    @pytest.fixture
    def setup_data_embargo(self):
        """Zero-duration labels so no purging, but embargo_td > 0 to test embargo only"""
        n_samples = 40
        X = pd.DataFrame(np.random.randn(n_samples, 2), columns=["a", "b"])
        starts = pd.date_range("2020-01-01", periods=n_samples, freq="D")
        # labels end same day → no purging, only embargo can remove samples
        t1 = pd.Series(starts, index=starts)
        return X, t1

    def test_split_returns_correct_structure(self, setup_data_no_overlap):
        """Test that split yields train/test indices"""
        X, t1 = setup_data_no_overlap
        cv = CombinatorialPurgedCV(
            n_splits=5, n_test_splits=2, embargo_td=pd.Timedelta(days=0)
        )

        splits = list(cv.split(X, t1))
        assert len(splits) > 0

        for train_idx, test_idx in splits:
            assert isinstance(train_idx, np.ndarray)
            assert isinstance(test_idx, np.ndarray)
            assert len(train_idx) == 60
            assert len(test_idx) == 40

    def test_purging_removes_overlapping_train_samples(self, setup_data_with_overlap):
        """Test that training samples whose label overlaps test window are purged"""
        X, t1 = setup_data_with_overlap
        cv = CombinatorialPurgedCV(
            n_splits=4, n_test_splits=1, embargo_td=pd.Timedelta(days=0)
        )

        for train_idx, test_idx in cv.split(X, t1):
            test_start = t1.index[test_idx].min()
            test_end = t1.iloc[test_idx].max()
            train_starts = t1.index[train_idx]
            train_ends = t1.iloc[train_idx].values

            df0 = (train_starts >= test_start) & (train_starts <= test_end)
            df1 = (train_ends >= test_start) & (train_ends <= test_end)
            df2 = (train_starts <= test_start) & (train_ends >= test_end)
            leaking = df0 | df1 | df2

            assert not leaking.any(), (
                f"Purging failed: {leaking.sum()} train samples overlap test window "
                f"[{test_start}, {test_end}]"
            )

    def test_embargo_removes_post_test_train_samples(self, setup_data_embargo):
        """Test that train samples starting within embargo_td after test end are removed"""
        X, t1 = setup_data_embargo
        embargo_td = pd.Timedelta(days=3)
        cv = CombinatorialPurgedCV(n_splits=4, n_test_splits=1, embargo_td=embargo_td)

        for train_idx, test_idx in cv.split(X, t1):
            test_end = t1.iloc[test_idx].max()
            train_starts = t1.index[train_idx]

            # No train sample should start in (test_end, test_end + embargo_td]
            in_embargo = (train_starts > test_end) & (
                train_starts <= test_end + embargo_td
            )
            assert not in_embargo.any(), (
                f"Embargo failed: {in_embargo.sum()} train samples start within "
                f"embargo window ({test_end}, {test_end + embargo_td}]"
            )

    def test_path_matrix_shape_and_coverage(self):
        """Test that path matrix has correct shape and every group appears in every path"""
        n_splits, n_test_splits = 6, 2
        cv = CombinatorialPurgedCV(
            n_splits=n_splits,
            n_test_splits=n_test_splits,
            embargo_td=pd.Timedelta(days=0),
        )
        total_splits = math.comb(n_splits, n_test_splits)
        phi = total_splits * n_test_splits // n_splits

        pm = cv.get_path_matrix()

        # Shape: (N x phi)
        assert pm.shape == (n_splits, phi)

        # No NaN values - every group is assigned to every path
        assert not pm.isna().any().any()

        # All split indices are valid
        assert pm.values.min() >= 0
        assert pm.values.max() < total_splits

        # Each group's path assignments are all distinct splits
        for group_idx in range(n_splits):
            row = pm.iloc[group_idx].values
            assert len(row) == len(set(row)), (
                f"Group {group_idx} has duplicate split assignments"
            )

    def test_path_matrix_visual(self):
        """Print path matrix for visual inspection"""
        n_splits, n_test_splits = 6, 2
        cv = CombinatorialPurgedCV(
            n_splits=n_splits,
            n_test_splits=n_test_splits,
            embargo_td=pd.Timedelta(days=0),
        )
        pm = cv.get_path_matrix()
        print("\n--- Path Matrix (rows=Groups, cols=Paths, values=Split index) ---")
        print(pm.to_string())
        print(f"\nShape: {pm.shape}")
        print(f"phi (unique paths): {pm.shape[1]}")
        print(f"total splits: {math.comb(n_splits, n_test_splits)}")
