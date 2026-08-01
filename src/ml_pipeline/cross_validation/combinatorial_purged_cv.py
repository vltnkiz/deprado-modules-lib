import math
from itertools import combinations

import numpy as np
import pandas as pd

from ml_pipeline.cross_validation.purge_embargo import get_embargo_mask, get_purge_mask


class CombinatorialPurgedCV:
    def __init__(self, n_splits, n_test_splits, embargo_td):
        """
        n_splits: Total number of groups (N)
        n_test_splits: Number of groups in the test set (k)
        embargo_td: pandas.Timedelta, the embargo buffer
        """
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_td = embargo_td

    def split(self, X, t1):
        """
        X: pandas DataFrame of features
        t1: pandas Series where index is start time, and values are end times
        Yields: train_indices, test_indices (as numpy arrays)
        """
        indices = np.arange(X.shape[0])
        groups = np.array_split(indices, self.n_splits)
        test_combinations = list(combinations(range(self.n_splits), self.n_test_splits))

        for test_group_indices in test_combinations:
            test_indices = np.concatenate([groups[i] for i in test_group_indices])
            train_indices = np.concatenate(
                [groups[i] for i in range(self.n_splits) if i not in test_group_indices]
            )

            train_starts = t1.index[train_indices]
            train_ends = t1.iloc[train_indices].values

            purge_mask = np.zeros(len(train_indices), dtype=bool)
            embargo_mask = np.zeros(len(train_indices), dtype=bool)

            for i in test_group_indices:
                grp_start = t1.index[groups[i]].min()
                grp_end = t1.iloc[groups[i]].max()
                purge_mask |= get_purge_mask(
                    train_starts, train_ends, grp_start, grp_end
                )
                embargo_mask |= get_embargo_mask(train_starts, grp_end, self.embargo_td)

            train_indices = train_indices[~purge_mask & ~embargo_mask]

            yield train_indices, test_indices

    def get_path_matrix(self):
        """
        Returns a pandas DataFrame representing the path assignment matrix.
        Rows = Group Index, Columns = Split Index.
        Values = Path ID (1 to phi). NaN means the group is in the train set.
        """
        total_splits = math.comb(self.n_splits, self.n_test_splits)
        phi = (
            total_splits * self.n_test_splits // self.n_splits
        )  # Number of unique paths

        test_combinations = list(combinations(range(self.n_splits), self.n_test_splits))

        path_matrix = np.full((self.n_splits, phi), np.nan)
        group_counters = np.zeros(self.n_splits, dtype=int)

        for split_idx, test_groups in enumerate(test_combinations):
            for group_idx in test_groups:
                path_matrix[group_idx][group_counters[group_idx]] = split_idx
                group_counters[group_idx] += 1

        return pd.DataFrame(
            path_matrix,
            index=[f"Group {i}" for i in range(self.n_splits)],
            columns=[f"Path {j}" for j in range(phi)],
        )
