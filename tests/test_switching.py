import numpy as np
import pytest

from rhpy_seq.switching import (expected_max_bounds, expected_max_independent, expected_weight_from_probs,
                                region_of_distance, switching_weight, switching_weight_derivative,
                                switching_weight_paper_form, switching_weight_second_derivative,
                                transition_bin_of_distance)
from rhpy_seq.rhpy_interface import expected_max_independent_common_v


def test_endpoints_and_midpoint():
    assert switching_weight(4.55) == 1.0
    assert switching_weight(4.75) == 0.0
    assert switching_weight(4.65) == pytest.approx(0.5, abs=1e-12)
    assert switching_weight(3.0) == 1.0 and switching_weight(9.0) == 0.0


def test_matches_literal_eq2():
    d = np.linspace(3.5, 5.5, 5001)
    assert np.allclose(switching_weight(d), switching_weight_paper_form(d), atol=1e-12)


def test_value_continuity():
    for x in (4.55, 4.75):
        for h in (1e-6, 1e-8):
            assert abs(switching_weight(x - h) - switching_weight(x + h)) < 1e-5


def test_first_derivative_continuous():
    # analytic derivative is 0 on both sides of each boundary
    # |w'(x +/- h)| -> 0 linearly in h (w' = 6 t (t - 1) / D, |w'| ~ 6 h / D^2 = 150 h)
    for x in (4.55, 4.75):
        for h in (1e-7, -1e-7, 1e-9, -1e-9):
            assert abs(switching_weight_derivative(x + h)) <= 151 * abs(h)
    # numerical derivative agrees with the analytic one inside
    d = np.linspace(4.56, 4.74, 50)
    h = 1e-6
    num = (switching_weight(d + h) - switching_weight(d - h)) / (2 * h)
    assert np.allclose(num, switching_weight_derivative(d), atol=1e-4)


def test_second_derivative_is_NOT_continuous_for_cubic():
    """Eq. 2 is C1 but not C2: documents the correction to the C2 claim."""
    D = 0.2
    assert switching_weight_second_derivative(4.55 + 1e-9) == pytest.approx(-6 / D ** 2, rel=1e-6)
    assert switching_weight_second_derivative(4.75 - 1e-9) == pytest.approx(6 / D ** 2, rel=1e-6)
    assert switching_weight_second_derivative(4.55 - 1e-9) == 0.0


def test_quintic_is_c2():
    for x in (4.55, 4.75):
        assert abs(switching_weight_second_derivative(x + 1e-9, kind="quintic_c2")) < 1e-4
        assert abs(switching_weight_second_derivative(x - 1e-9, kind="quintic_c2")) < 1e-4


def test_monotone():
    d = np.linspace(3, 6, 10001)
    assert np.all(np.diff(switching_weight(d)) <= 1e-15)


def test_regions_boundaries():
    r = region_of_distance([4.55, 4.5500001, 4.75, 4.7500001])
    assert list(r) == [1, 2, 2, 0]
    b = transition_bin_of_distance([4.55, 4.56, 4.60, 4.75, 4.76], 4)
    assert list(b) == [-1, 0, 0, 3, -1]


def test_expected_weight_and_bounds():
    e = expected_weight_from_probs([0.5, 0.0], [0.2, 1.0], 0.5)
    assert np.allclose(e, [0.6, 0.5])
    lo, hi = expected_max_bounds([0.2, 0.3])
    assert lo == 0.3 and hi == pytest.approx(0.5)


def test_expected_max_independent_against_monte_carlo():
    rng = np.random.default_rng(0)
    p_in = np.array([0.3, 0.1, 0.05])
    p_tr = np.array([0.1, 0.2, 0.1])
    v = np.array([0.4, 0.6, 0.5])
    u = rng.random((200000, 3))
    W = np.where(u < p_in, 1.0, np.where(u < p_in + p_tr, v, 0.0))
    mc = W.max(axis=1).mean()
    assert expected_max_independent(p_in, p_tr, v) == pytest.approx(mc, abs=3e-3)
    lo, hi = expected_max_bounds(p_in + p_tr * v)
    assert lo - 1e-9 <= mc <= hi + 1e-9
    # closed form with a common v
    assert expected_max_independent_common_v(p_in, p_tr, 0.5) == pytest.approx(
        expected_max_independent(p_in, p_tr, 0.5), abs=1e-12)
