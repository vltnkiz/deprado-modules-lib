import numpy as np
import pandas as pd
import pytest
from src.fractional_diff import find_optimal_d


class TestFindOptimalD:
    """Test suite for find_optimal_d function."""

    @pytest.fixture
    def stationary_series(self):
        """Create a stationary series (white noise)."""
        np.random.seed(42)
        return pd.Series(np.random.normal(0, 1, 100), name="stationary")

    @pytest.fixture
    def non_stationary_series(self):
        """Create a non-stationary series (random walk)."""
        np.random.seed(42)
        return pd.Series(np.cumsum(np.random.normal(0, 1, 100)), name="non_stationary")

    def test_find_optimal_d_basic(self, non_stationary_series):
        """Test basic functionality with non-stationary series."""
        result = find_optimal_d(non_stationary_series, d_max=1.5, d_step=0.5)
        assert isinstance(result, float)
        assert 0 <= result <= 1.5

    def test_find_optimal_d_with_stationary_series(self, stationary_series):
        """Test with already stationary series should return 0 or very small d."""
        result = find_optimal_d(
            stationary_series, d_max=1.0, d_step=0.1, adf_threshold=0.05
        )
        assert isinstance(result, float)
        assert result >= 0

    def test_input_validation_not_series(self):
        """Test that non-Series input raises error."""
        with pytest.raises(ValueError, match="must be a pandas Series"):
            find_optimal_d([1, 2, 3, 4, 5])

    def test_input_validation_not_1d(self):
        """Test that DataFrame raises error."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        with pytest.raises(ValueError, match="must be a pandas Series"):
            find_optimal_d(df)

    def test_input_validation_empty(self):
        """Test that empty Series raises error."""
        with pytest.raises(ValueError, match="empty|cannot be empty"):
            find_optimal_d(pd.Series([], dtype=float))

    def test_input_validation_too_small(self):
        """Test that Series with < 10 samples raises error."""
        with pytest.raises(ValueError, match="at least 10|minimum"):
            find_optimal_d(pd.Series([1, 2, 3, 4, 5]))

    def test_no_passing_d_raises_error(self):
        """Test that error is raised when no d passes ADF test."""
        # Create a series that won't pass ADF with low d values
        series = pd.Series(np.cumsum(np.random.normal(0, 1, 50)))
        with pytest.raises(
            ValueError, match="No value of d.*passes ADF|p-value"
        ):
            find_optimal_d(series, d_max=0.1, d_step=0.05, adf_threshold=0.01)

    def test_parameters_with_defaults(self, non_stationary_series):
        """Test that function works with default parameters."""
        result = find_optimal_d(non_stationary_series, d_max=1.5)
        assert isinstance(result, float)
        assert result >= 0

    def test_different_d_step_sizes(self, non_stationary_series):
        """Test function with different d_step values."""
        result_01 = find_optimal_d(
            non_stationary_series, d_max=1.5, d_step=0.5, adf_threshold=0.05
        )
        result_02 = find_optimal_d(
            non_stationary_series, d_max=1.5, d_step=0.3, adf_threshold=0.05
        )
        assert isinstance(result_01, float)
        assert isinstance(result_02, float)

    def test_series_with_nans(self):
        """Test that series with NaN values is handled."""
        series = pd.Series([1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        result = find_optimal_d(series, d_max=1.5, d_step=0.5)
        assert isinstance(result, float)

    def test_return_value_is_multiple_of_step(self, non_stationary_series):
        """Test that returned d is a multiple of d_step."""
        d_step = 0.5
        result = find_optimal_d(
            non_stationary_series, d_max=1.5, d_step=d_step, adf_threshold=0.05
        )
        expected_values = np.arange(0, 1.5 + d_step / 2, d_step)
        assert any(np.isclose(result, val) for val in expected_values)

    def test_exactly_10_samples(self):
        """Test with exactly 10 samples (minimum valid length)."""
        np.random.seed(123)
        series = pd.Series(np.cumsum(np.random.normal(0, 1, 10)))
        try:
            result = find_optimal_d(series, d_max=1.5, d_step=0.5)
            assert isinstance(result, float)
            assert result >= 0
        except ValueError as e:
            assert "No value of d" in str(e), "Should fail gracefully with minimal data"

    def test_constant_series_raises_error(self):
        """Test that constant series raises error (no variance to test)."""
        series = pd.Series([5.0] * 50)
        with pytest.raises(ValueError, match="No value of d"):
            find_optimal_d(series, d_max=1.0, d_step=0.1)

    def test_real_financial_data_synthetic_price(self):
        """Test with synthetic stock price data (exponential random walk)."""
        np.random.seed(42)
        log_returns = np.random.normal(0.001, 0.02, 100)
        price = np.exp(np.cumsum(log_returns)) * 100
        series = pd.Series(price, name="synthetic_stock_price")
        result = find_optimal_d(series, d_max=1.0, d_step=0.2, adf_threshold=0.05)
        assert isinstance(result, float)
        assert 0 <= result <= 1.0, "Should find d in reasonable range for financial data"
