from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np


class CombinatorialSymmetricCV:
    """
    Combinatorially Symmetric Cross-Validation (CSCV)
    for estimating the Probability of Backtest Overfitting (PBO).
    """

    def __init__(self, n_splits: int = 16):
        # Ensure S is an even number as required by the math
        if n_splits % 2 != 0:
            raise ValueError("Number of splits (S) must be an even number.")
        self.S = n_splits
        self.S_half = int(n_splits / 2)
        self.logits = None
        self.pbo = None

    def _generate_combinations(self, num_observations: int):
        """
        Returns the indices for the In-Sample and Out-Of-Sample sets.
        """
        subset_size = num_observations // self.S
        indices = np.arange(subset_size * self.S).reshape(self.S, subset_size)
        indices_combinations = list(combinations(range(self.S), self.S_half))

        for combination in indices_combinations:
            is_combination_set = np.concatenate([indices[i] for i in combination])
            oos_combination_set = np.concatenate(
                [indices[i] for i in range(self.S) if i not in combination]
            )

            yield is_combination_set, oos_combination_set

    def _calculate_performance(self, pnl_slice: np.ndarray):
        """
        Calculates the performance metric (e.g., Sharpe Ratio)
        for a given slice of the PnL matrix.
        """
        mean_returns = np.mean(pnl_slice, axis=0)
        std_returns = np.std(pnl_slice, axis=0)
        sharpe_ratios = np.where(std_returns != 0, mean_returns / std_returns, 0.0)
        return sharpe_ratios

    def _calculate_logit(self, is_performance, oos_performance):
        """
        Finds the optimal IS strategy, determine its OOS rank,
        and calculate the logit lambda_c.
        """
        is_best_idx = np.argmax(is_performance)

        oos_ranks = np.argsort(np.argsort(oos_performance))
        oos_rank = oos_ranks[is_best_idx]

        n = len(oos_performance)
        relative_rank = oos_rank / (n + 1)
        logit = (
            np.log(relative_rank / (1 - relative_rank))
            if 0 < relative_rank < 1
            else np.nan
        )
        return logit

    def estimate_pbo(self, M: np.ndarray):
        """
        Loops through all perf. combinations, collects the logits, and calculates
        the final PBO.
        """
        logits = []
        num_observations = M.shape[0]
        for is_indices, oos_indices in self._generate_combinations(num_observations):
            is_data = M[is_indices]
            oos_data = M[oos_indices]

            is_performance = self._calculate_performance(is_data)
            oos_performance = self._calculate_performance(oos_data)
            logit = self._calculate_logit(is_performance, oos_performance)
            logits.append(logit)

        self.logits = np.array(logits)
        self.pbo = np.mean(self.logits < 0)
        return self.pbo

    def plot_logits_histogram(self, bins: int = 30, figsize: tuple = (8, 5)):
        """Plots histogram of the logits distribution."""
        if self.logits is None:
            raise RuntimeError("No logits found. Run estimate_pbo() first.")

        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(
            self.logits[~np.isnan(self.logits)],
            bins=bins,
            edgecolor="black",
            color="steelblue",
            alpha=0.8,
        )
        ax.axvline(
            0,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"logit=0  (PBO={self.pbo:.3f})",
        )
        ax.axvline(
            np.nanmean(self.logits),
            color="orange",
            linestyle="--",
            linewidth=1.5,
            label=f"mean={np.nanmean(self.logits):.3f}",
        )
        ax.set_title("CSCV Logits Distribution")
        ax.set_xlabel("Logit λ")
        ax.set_ylabel("Frequency")
        ax.legend()
        plt.tight_layout()
        plt.show()
        return fig, ax
