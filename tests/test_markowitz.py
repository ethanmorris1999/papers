import numpy as np
import pytest

from utils import (
    global_minimum_variance_weights,
    long_only_minimum_variance_weights,
    portfolio_moments,
    tangency_portfolio_weights,
    target_minimum_variance_weights,
)


EXPECTED_RETURNS = np.array([0.06, 0.09, 0.14])
COVARIANCE = np.array(
    [
        [0.0100, 0.0018, 0.0011],
        [0.0018, 0.0225, 0.0030],
        [0.0011, 0.0030, 0.0400],
    ]
)


def test_portfolio_moments_match_matrix_formulas() -> None:
    weights = np.array([0.5, 0.3, 0.2])

    moments = portfolio_moments(weights, EXPECTED_RETURNS, COVARIANCE)

    assert moments.expected_return == pytest.approx(weights @ EXPECTED_RETURNS)
    assert moments.variance == pytest.approx(weights @ COVARIANCE @ weights)
    assert moments.volatility == pytest.approx(np.sqrt(moments.variance))


def test_global_minimum_variance_weights_satisfy_first_order_condition() -> None:
    weights = global_minimum_variance_weights(COVARIANCE)

    marginal_variances = COVARIANCE @ weights
    assert weights.sum() == pytest.approx(1.0)
    assert marginal_variances == pytest.approx(np.repeat(marginal_variances.mean(), 3))


def test_target_minimum_variance_weights_meet_both_constraints() -> None:
    target_return = 0.105

    weights = target_minimum_variance_weights(EXPECTED_RETURNS, COVARIANCE, target_return)

    assert weights.sum() == pytest.approx(1.0)
    assert weights @ EXPECTED_RETURNS == pytest.approx(target_return)


def test_target_solution_has_lower_variance_than_feasible_perturbations() -> None:
    target_return = 0.105
    weights = target_minimum_variance_weights(EXPECTED_RETURNS, COVARIANCE, target_return)
    constraint_matrix = np.vstack([np.ones(3), EXPECTED_RETURNS])
    null_direction = np.linalg.svd(constraint_matrix)[2][-1]
    candidate_variances = [
        (weights + scale * null_direction) @ COVARIANCE @ (weights + scale * null_direction)
        for scale in (-0.5, -0.1, 0.1, 0.5)
    ]

    assert weights @ COVARIANCE @ weights < min(candidate_variances)


def test_long_only_global_solution_respects_bounds() -> None:
    weights = long_only_minimum_variance_weights(EXPECTED_RETURNS, COVARIANCE)

    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)


def test_long_only_target_solution_meets_return_constraint() -> None:
    target_return = 0.12

    weights = long_only_minimum_variance_weights(EXPECTED_RETURNS, COVARIANCE, target_return)

    assert weights.sum() == pytest.approx(1.0)
    assert weights @ EXPECTED_RETURNS == pytest.approx(target_return, abs=1e-9)
    assert np.all(weights >= 0.0)


def test_tangency_weights_have_equal_excess_return_per_marginal_risk() -> None:
    risk_free_rate = 0.025
    weights = tangency_portfolio_weights(EXPECTED_RETURNS, COVARIANCE, risk_free_rate)
    marginal_risk = COVARIANCE @ weights
    excess_returns = EXPECTED_RETURNS - risk_free_rate

    assert weights.sum() == pytest.approx(1.0)
    assert excess_returns / marginal_risk == pytest.approx(
        np.repeat((excess_returns / marginal_risk).mean(), 3)
    )


@pytest.mark.parametrize(
    "covariance,match",
    [
        ([[0.04, 0.01]], "square"),
        ([[0.04, 0.02], [0.01, 0.03]], "symmetric"),
        ([[0.04, 0.04], [0.04, 0.04]], "positive definite"),
        ([[0.04, np.nan], [np.nan, 0.03]], "finite"),
    ],
)
def test_covariance_validation_rejects_invalid_matrices(covariance, match) -> None:
    with pytest.raises(ValueError, match=match):
        global_minimum_variance_weights(covariance)


def test_portfolio_moments_require_fully_invested_matching_inputs() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        portfolio_moments([0.4, 0.4, 0.1], EXPECTED_RETURNS, COVARIANCE)
    with pytest.raises(ValueError, match="same length"):
        portfolio_moments([0.5, 0.5], EXPECTED_RETURNS, COVARIANCE)


def test_long_only_target_must_be_attainable() -> None:
    with pytest.raises(ValueError, match="expected-return range"):
        long_only_minimum_variance_weights(EXPECTED_RETURNS, COVARIANCE, 0.20)


def test_tangency_portfolio_requires_positive_excess_return() -> None:
    with pytest.raises(ValueError, match="positive excess return"):
        tangency_portfolio_weights(EXPECTED_RETURNS, COVARIANCE, 0.20)
