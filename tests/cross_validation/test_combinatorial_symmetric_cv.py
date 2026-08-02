import numpy as np
import pytest
from math import comb
from ml_pipeline.cross_validation.combinatorial_symmetric_cv import CombinatorialSymmetricCV

T = 1600
N = 20
S = 16

RNG = np.random.default_rng(seed=42)


def make_noise_matrix(t: int = T, n: int = N) -> np.ndarray:
    """Pure-noise strategies: each column is i.i.d. N(0,1)."""
    return RNG.standard_normal((t, n))


def make_mixed_matrix(t: int = T, n: int = N, n_good: int = 5) -> np.ndarray:
    """n_good strategies have a positive drift; the rest are pure noise."""
    M = RNG.standard_normal((t, n))
    M[:, :n_good] += 0.05
    return M


@pytest.fixture(scope="module")
def noise_M():
    return make_noise_matrix()


@pytest.fixture(scope="module")
def mixed_M():
    return make_mixed_matrix()


@pytest.fixture
def cscv():
    return CombinatorialSymmetricCV(n_splits=S)


class TestEstimatePBO:
    def test_returns_float(self, cscv, noise_M):
        pbo = cscv.estimate_pbo(noise_M)
        assert isinstance(float(pbo), float)

    def test_pbo_in_unit_interval(self, cscv, noise_M):
        pbo = cscv.estimate_pbo(noise_M)
        assert 0.0 <= pbo <= 1.0

    def test_pbo_stored_on_instance(self, cscv, noise_M):
        pbo = cscv.estimate_pbo(noise_M)
        assert cscv.pbo == pbo

    def test_logits_stored_on_instance(self, cscv, noise_M):
        cscv.estimate_pbo(noise_M)
        assert cscv.logits is not None
        assert isinstance(cscv.logits, np.ndarray)

    def test_logits_length_equals_c_s_half(self, cscv, noise_M):
        """Number of logits must equal C(S, S/2)."""
        cscv.estimate_pbo(noise_M)
        assert len(cscv.logits) == comb(S, S // 2)

    def test_noise_pbo_near_half(self, noise_M):
        """For pure-noise strategies PBO ≈ 0.5."""
        cv = CombinatorialSymmetricCV(n_splits=S)
        pbo = cv.estimate_pbo(noise_M)
        assert abs(pbo - 0.5) < 0.2, f"Expected PBO ≈ 0.5 for noise, got {pbo:.3f}"

    def test_mixed_pbo_lower_than_noise(self, noise_M, mixed_M):
        """Strategies with genuine drift should show lower overfitting probability."""
        cv_noise = CombinatorialSymmetricCV(n_splits=S)
        cv_mixed = CombinatorialSymmetricCV(n_splits=S)
        pbo_noise = cv_noise.estimate_pbo(noise_M)
        pbo_mixed = cv_mixed.estimate_pbo(mixed_M)
        assert pbo_mixed <= pbo_noise

    def test_reruns_overwrite_previous_results(self, cscv, noise_M, mixed_M):
        """Calling estimate_pbo twice must update stored state."""
        cscv.estimate_pbo(noise_M)
        logits_first = cscv.logits.copy()
        cscv.estimate_pbo(mixed_M)
        assert not np.array_equal(cscv.logits, logits_first)