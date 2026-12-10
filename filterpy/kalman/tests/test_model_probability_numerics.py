# -*- coding: utf-8 -*-
"""Regression tests for numerically stable multi-model probability updates.

When an observation lies far from every motion mode, the Gaussian
likelihood of each Kalman filter can underflow to zero (and filterpy's
``KalmanFilter.likelihood`` then returns the common floor
``sys.float_info.min``). The old MMAE/IMM updates multiplied these raw
likelihoods into the mode probabilities and normalized, so two modes with
very different *relative* likelihoods both ended up at ``1/N`` (e.g.
``[0.5, 0.5]``).

The updates now combine the transition/prior probabilities with the
full-range log-likelihoods via a stable log-sum-exp normalization. These
tests verify, against independently computed Bayesian references:

* extreme (both-likelihood-underflow) posteriors agree to well within the
  required absolute tolerance of 1e-9;
* the IMM Markov transition prior (``cbar = mu @ M``, ``M[i, j]`` =
  probability of switching from mode ``i`` to mode ``j``) and mode-label
  permutations keep their meaning;
* probabilities stay finite and normalized over consecutive observations;
* the blended bank/IMM state and covariance use the corrected posterior
  weights (including the following predict cycle).
"""

from __future__ import absolute_import, division

import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from filterpy.kalman import IMMEstimator, KalmanFilter, MMAEFilterBank
from filterpy.common.helpers import normalize_log_weights


# Geometry of the extreme regime used below. With innovation variance
# S = P + R = 100 the observation z = 393 is roughly 38-39 standard
# deviations from both modes at means 0 and 3, so BOTH raw likelihoods
# underflow (log-likelihoods around -775 and -764), while their ratio is
# still very different from one (Bayes posterior of the left mode ~ 8e-6).
EXTREME_MEANS = (0.0, 3.0)
EXTREME_VARIANCE = 99.0
EXTREME_R = 1.0
EXTREME_Z = 393.0
ABS_TOLERANCE = 1e-9


def make_1d_filter(mean, variance, R=1.0, F=1.0, Q=0.0):
    """Build a minimal scalar-state, scalar-measurement Kalman filter."""
    kf = KalmanFilter(dim_x=1, dim_z=1)
    kf.x = np.array([mean], dtype=float)
    kf.P = np.array([[variance]], dtype=float)
    kf.F = np.array([[F]], dtype=float)
    kf.H = np.array([[1.0]], dtype=float)
    kf.R = np.array([[R]], dtype=float)
    kf.Q = np.array([[Q]], dtype=float)
    return kf


def log_bayes_reference(prior, log_likelihoods):
    """Independent log-space Bayes normalization (softmax with max shift)."""
    log_weights = np.log(np.asarray(prior, dtype=float)) + \
        np.asarray(log_likelihoods, dtype=float)
    shifted = log_weights - np.max(log_weights)
    weights = np.exp(shifted)
    return weights / weights.sum()


def extreme_log_likelihoods():
    """Independent scipy reference log-likelihoods for the extreme scene."""
    return np.array([
        norm.logpdf(EXTREME_Z, mean,
                    np.sqrt(EXTREME_VARIANCE + EXTREME_R))
        for mean in EXTREME_MEANS
    ])


def assert_valid_probabilities(probs):
    probs = np.asarray(probs, dtype=float)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert probs.sum() == pytest.approx(1.0, abs=1e-14)


def test_normalize_log_weights_preserves_extreme_ratios():
    # A log-weight gap of 30 is invisible to raw exp() products after the
    # individual masses underflow, but the softmax must recover the ratio.
    log_weights = np.array([-100000.0, -99970.0])
    weights = normalize_log_weights(log_weights)
    expected = log_bayes_reference(np.ones(2) / 2.0,
                                   log_weights - np.log(0.5))
    assert_allclose(weights, expected, atol=1e-15)
    assert_valid_probabilities(weights)
    assert weights[0] == pytest.approx(1.0 / (1.0 + np.exp(30.0)), rel=1e-12)

    # All-zero masses degrade to a valid uniform vector instead of NaN.
    uniform = normalize_log_weights(np.array([-np.inf, -np.inf]))
    assert_allclose(uniform, [0.5, 0.5])


def test_extreme_scene_actually_underflows_raw_likelihoods():
    """Pin the test scene to the reported failure regime."""
    log_liks = extreme_log_likelihoods()
    assert np.all(log_liks < np.log(sys.float_info.min))
    assert np.all(np.exp(log_liks) == 0.0)

    filters = [make_1d_filter(m, EXTREME_VARIANCE, EXTREME_R)
               for m in EXTREME_MEANS]
    bank = MMAEFilterBank(filters, (0.5, 0.5), dim_x=1)
    bank.update(np.array([[EXTREME_Z]]))
    # The KalmanFilter likelihood property clamps every underflowed value
    # to the same floor -- exactly the information loss the fix avoids.
    assert all(f.likelihood == sys.float_info.min for f in filters)


def test_mmae_extreme_posterior_matches_bayes_to_1e_9():
    log_liks = extreme_log_likelihoods()
    expected = log_bayes_reference((0.5, 0.5), log_liks)

    filters = [make_1d_filter(m, EXTREME_VARIANCE, EXTREME_R)
               for m in EXTREME_MEANS]
    bank = MMAEFilterBank(filters, (0.5, 0.5), dim_x=1)
    bank.update(np.array([[EXTREME_Z]]))

    assert_valid_probabilities(bank.p)
    # The task's acceptance criterion: absolute difference <= 1e-9 for
    # every mode versus the corresponding Bayesian result.
    assert np.max(np.abs(bank.p - expected)) <= ABS_TOLERANCE
    # The log-space update is in fact accurate to machine precision.
    assert_allclose(bank.p, expected, atol=1e-12)
    # The old code reported the symmetric 0.5/0.5 collapse here.
    assert not np.allclose(bank.p, [0.5, 0.5], atol=1e-6)
    assert bank.p[0] < 1e-4 and bank.p[1] > 0.999


@pytest.mark.parametrize("mu0,transition", [
    ([0.5, 0.5], np.array([[0.97, 0.03], [0.03, 0.97]])),
    ([0.8, 0.2], np.array([[0.9, 0.1], [0.2, 0.8]])),
    ([0.3, 0.7], np.array([[0.1, 0.9], [0.2, 0.8]])),
])
def test_imm_extreme_posterior_uses_transition_prior(mu0, transition):
    log_liks = extreme_log_likelihoods()

    # The code's convention is M[i, j] = P(switch from mode i to mode j),
    # so the predicted mode prior is cbar = mu @ M.
    cbar0 = np.asarray(mu0, dtype=float) @ transition
    expected = log_bayes_reference(cbar0, log_liks)

    filters = [make_1d_filter(m, EXTREME_VARIANCE, EXTREME_R)
               for m in EXTREME_MEANS]
    imm = IMMEstimator(filters, mu0, transition)
    assert_allclose(imm.cbar, cbar0)

    imm.update(np.array([[EXTREME_Z]]))

    assert_valid_probabilities(imm.mu)
    assert np.max(np.abs(imm.mu - expected)) <= ABS_TOLERANCE
    assert_allclose(imm.mu, expected, atol=1e-12)
    assert np.all(np.isfinite(imm.omega))
    assert imm.likelihood.shape == (2,)


def test_imm_label_swap_preserves_transition_semantics():
    """Swapping mode labels (and permuting mu and M accordingly) must only
    permute the posterior labels; the blended state/covariance are
    invariant. Exercised over full predict/update cycles with extreme obs.
    """
    means = [0.0, 8.0]
    variances = [2.0, 5.0]
    mu = [0.7, 0.3]
    transition = np.array([[0.95, 0.05], [0.10, 0.90]])
    observations = [300.0, 305.0, 298.0]

    original = IMMEstimator(
        [make_1d_filter(means[0], variances[0], Q=0.1),
         make_1d_filter(means[1], variances[1], Q=0.1)],
        mu, transition)

    swapped = IMMEstimator(
        [make_1d_filter(means[1], variances[1], Q=0.1),
         make_1d_filter(means[0], variances[0], Q=0.1)],
        mu[::-1], transition[::-1, ::-1])

    for z in observations:
        original.predict()
        swapped.predict()
        # Predicted mixed state/covariance are label-invariant.
        assert_allclose(original.x_prior, swapped.x_prior, atol=1e-10)
        assert_allclose(original.P_prior, swapped.P_prior, rtol=1e-10)

        original.update(np.array([z]))
        swapped.update(np.array([z]))

        assert_allclose(original.mu, swapped.mu[::-1], atol=1e-12)
        assert_allclose(original.cbar, swapped.cbar[::-1], atol=1e-12)
        assert_allclose(original.omega, swapped.omega[::-1, ::-1], atol=1e-12)
        assert_allclose(original.x, swapped.x, atol=1e-8)
        assert_allclose(original.P, swapped.P, rtol=1e-8)
        assert_allclose(original.x_post, swapped.x_post, atol=1e-8)
        assert_allclose(original.P_post, swapped.P_post, rtol=1e-8)


def test_mmae_consecutive_extreme_observations_remain_consistent():
    rng = np.random.default_rng(42)
    observations = [200.0 + 0.5 * k + rng.normal(0.0, 1.0)
                    for k in range(10)]

    bank = MMAEFilterBank(
        [make_1d_filter(0.0, 4.0, R=1.0, Q=0.5),
         make_1d_filter(10.0, 9.0, R=1.0, Q=0.5)],
        (0.5, 0.5), dim_x=1)

    # Independent cumulative log-Bayes recursion over the whole sequence.
    cumulative_log_weights = np.log(np.array([0.5, 0.5]))

    for z in observations:
        bank.predict()
        bank.update(np.array([z]))

        step_log_liks = np.array([f.log_likelihood for f in bank.filters])
        cumulative_log_weights += step_log_liks
        expected = normalize_log_weights(cumulative_log_weights)

        assert_allclose(bank.p, expected, atol=1e-10)
        assert_valid_probabilities(bank.p)

        # The reported bank state/covariance must be the mixture of the
        # updated filter states weighted by the CORRECTED posterior.
        states = np.array([f.x.item() for f in bank.filters])
        covs = np.array([f.P.item() for f in bank.filters])
        expected_x = np.dot(bank.p, states)
        expected_P = np.dot(bank.p, covs + (states - expected_x) ** 2)
        assert_allclose(bank.x.ravel(), [expected_x], atol=1e-9)
        assert_allclose(bank.P.ravel(), [expected_P], rtol=1e-9)


def test_imm_consecutive_extreme_observations_remain_consistent():
    rng = np.random.default_rng(7)
    observations = [200.0 + 0.4 * k + rng.normal(0.0, 1.5)
                    for k in range(10)]
    transition = np.array([[0.97, 0.03], [0.03, 0.97]])

    imm = IMMEstimator(
        [make_1d_filter(0.0, 4.0, R=1.0, Q=0.5),
         make_1d_filter(10.0, 9.0, R=1.0, Q=0.5)],
        [0.5, 0.5], transition)

    mu_reference = np.array([0.5, 0.5])
    cbar_reference = mu_reference @ transition

    for z in observations:
        imm.predict()

        # The predict prior must be the cbar-weighted mixture of the
        # propagated (mixed) filter states and covariances.
        prior_states = np.array([f.x.item() for f in imm.filters])
        prior_covs = np.array([f.P.item() for f in imm.filters])
        expected_x_prior = np.dot(imm.cbar, prior_states)
        expected_P_prior = np.dot(
            imm.cbar, prior_covs + (prior_states - expected_x_prior) ** 2)
        assert_allclose(imm.x_prior.ravel(), [expected_x_prior], atol=1e-9)
        assert_allclose(imm.P_prior.ravel(), [expected_P_prior], rtol=1e-9)

        imm.update(np.array([z]))

        log_liks = np.array([f.log_likelihood for f in imm.filters])
        mu_reference = log_bayes_reference(cbar_reference, log_liks)
        cbar_reference = mu_reference @ transition

        assert_allclose(imm.mu, mu_reference, atol=1e-12)
        assert_valid_probabilities(imm.mu)

        # Posterior blended state/covariance follow the corrected mu.
        post_states = np.array([f.x.item() for f in imm.filters])
        post_covs = np.array([f.P.item() for f in imm.filters])
        expected_x = np.dot(imm.mu, post_states)
        expected_P = np.dot(imm.mu, post_covs + (post_states - expected_x) ** 2)
        assert_allclose(imm.x.ravel(), [expected_x], atol=1e-9)
        assert_allclose(imm.P.ravel(), [expected_P], rtol=1e-9)


def test_imm_zero_transition_column_does_not_produce_nan():
    # With an identity transition an extremely decisive update can drive one
    # posterior (and hence its cbar column) to exactly zero; mixing must stay
    # finite instead of producing 0/0 NaNs that poison later predictions.
    imm = IMMEstimator(
        [make_1d_filter(0.0, 1.0, R=1.0),
         make_1d_filter(10.0, 1.0, R=1.0)],
        [0.5, 0.5], np.eye(2))

    for z in (1000.0, 1001.0):
        imm.update(np.array([[z]]))
        assert_valid_probabilities(imm.mu)
        assert np.all(np.isfinite(imm.omega))
        imm.predict()
        assert np.all(np.isfinite(imm.x_prior))
        assert np.all(np.isfinite(imm.P_prior))
        assert np.all(np.isfinite(imm.omega))
