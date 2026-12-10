# -*- coding: utf-8 -*-
"""Regression tests for NEES with singular (constrained) covariances.

A state estimator under exact deterministic constraints can legitimately
produce a singular covariance: its range is the constrained state subspace
and its null space holds the fixed directions.  The historical NEES
implementation called ``inv`` on every covariance and raised
``LinAlgError`` on the first singular entry, aborting the whole batch and
never distinguishing an error that stays inside the constraint subspace
from one that violates a constraint.

These tests pin the corrected behaviour:

* an error inside the active subspace yields the reduced-dimension NEES
  statistic to within an absolute tolerance of 1e-9;
* an error with a component outside the constraint subspace yields
  ``inf`` (an explicit incompatible result);
* rotating state coordinates together with the covariance leaves the
  result and the compatibility judgment unchanged;
* positive-definite covariances keep the original ``err.T @ inv(P) @ err``
  numerical meaning;
* one degenerate/incompatible entry in a batch never robs the other valid
  entries of their results.
"""

from __future__ import absolute_import, division

import numpy as np
import pytest
from scipy import linalg
from scipy.stats import ortho_group

from filterpy.stats import NEES

ABS_TOLERANCE = 1e-9


def _original_nees(err, cov):
    """The pre-fix per-sample expression."""
    return np.dot(err.T, linalg.inv(cov)).dot(err)


def _rotated_singular_problem(seed, n=4, rank=3):
    """Build Q, P = Q diag(w) Q' and an in-subspace error for one seed."""
    q = ortho_group.rvs(n, random_state=seed)
    eigvals = np.array([0.2, 1.5, 4.0] + [0.0] * (n - rank), dtype=float)
    cov = q @ np.diag(eigvals) @ q.T
    rng = np.random.default_rng(seed + 1000)
    err_reduced = rng.normal(size=rank) * 0.2
    err = q @ np.concatenate([err_reduced, np.zeros(n - rank)])
    reduced = float(np.sum(err_reduced ** 2 / eigvals[:rank]))
    return q, eigvals, cov, err, reduced


# ---------------------------------------------------------------------------
# Positive-definite behaviour is unchanged.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_nees_positive_definite_unchanged(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    a = rng.normal(size=(n, n))
    cov = a @ a.T + np.eye(n) * 0.5
    err = rng.normal(size=n)

    result = NEES(err[None, :], np.zeros((1, n)), [cov])[0]
    expected = float(_original_nees(err, cov))
    assert result == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_nees_positive_definite_batch_matches_original():
    rng = np.random.default_rng(11)
    n, steps = 4, 7
    xs = rng.normal(size=(steps, n))
    est_xs = xs + rng.normal(scale=0.1, size=(steps, n))
    ps = [np.eye(n) * (0.5 + 0.1 * i) for i in range(steps)]

    results = NEES(xs, est_xs, ps)
    expected = [
        float(_original_nees(xs[i] - est_xs[i], ps[i]))
        for i in range(steps)
    ]
    assert len(results) == steps
    for got, want in zip(results, expected):
        assert got == pytest.approx(want, rel=1e-14)


# ---------------------------------------------------------------------------
# Singular covariance: in-subspace errors match the reduced statistic.
# ---------------------------------------------------------------------------

def test_nees_axis_aligned_constraint_matches_reduced():
    # Third coordinate is fixed by a deterministic constraint.
    cov = np.diag([0.1, 0.2, 0.0]).astype(float)
    err = np.array([0.03, -0.05, 0.0])

    result = NEES(np.zeros((1, 3)), -err[None, :], [cov])[0]
    reduced = float(err[:2] @ linalg.inv(cov[:2, :2]) @ err[:2])

    assert np.isfinite(result)
    assert abs(result - reduced) <= ABS_TOLERANCE


@pytest.mark.parametrize("seed", range(20))
def test_nees_rotated_constraint_matches_reduced(seed):
    _, _, cov, err, reduced = _rotated_singular_problem(seed)
    result = NEES(np.zeros((1, 4)), -err[None, :], [cov])[0]
    assert np.isfinite(result)
    assert abs(result - reduced) <= ABS_TOLERANCE


def test_nees_coupled_singular_matches_pseudoinverse():
    # Rank-deficient but not block-diagonal in the state coordinates.
    rng = np.random.default_rng(7)
    factor = rng.normal(size=(3, 2))
    cov = factor @ np.diag([0.3, 0.7]) @ factor.T
    cov = cov / np.trace(cov) * 3.0
    _, vectors = np.linalg.eigh(cov)
    err = vectors[:, 1:] @ (rng.normal(size=2) * 0.1)

    result = NEES(np.zeros((1, 3)), -err[None, :], [cov])[0]
    reference = float(err @ np.linalg.pinv(cov) @ err)
    assert abs(result - reference) <= ABS_TOLERANCE


# ---------------------------------------------------------------------------
# Errors outside the constraint get an explicit incompatible result.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_nees_constraint_violation_is_incompatible(seed):
    q, eigvals, cov, err_in, _ = _rotated_singular_problem(
        seed, n=4, rank=3)
    violation = 0.5 + 0.1 * seed
    err_bad = err_in + q[:, 3] * violation

    result = NEES(np.zeros((1, 4)), -err_bad[None, :], [cov])[0]
    assert np.isinf(result) and result > 0.0


def test_nees_axis_aligned_violation_is_incompatible():
    cov = np.diag([1.0, 2.0, 0.0])
    err = np.array([0.1, -0.2, 0.37])  # constrained coordinate deviates
    assert np.isinf(NEES(np.zeros((1, 3)), -err[None, :], [cov])[0])


def test_nees_all_zero_covariance():
    cov = np.zeros((2, 2))
    assert NEES(np.zeros((1, 2)), np.zeros((1, 2)), [cov])[0] == 0.0
    err = np.array([1.0, 0.0])
    assert np.isinf(NEES(np.zeros((1, 2)), -err[None, :], [cov])[0])


# ---------------------------------------------------------------------------
# Rotation invariance.
# ---------------------------------------------------------------------------

def test_nees_rotation_invariance():
    rng = np.random.default_rng(42)
    n, rank = 5, 3
    q0 = ortho_group.rvs(n, random_state=1)
    eig = np.array([0.5, 2.0, 3.5, 0.0, 0.0])
    cov0 = q0 @ np.diag(eig) @ q0.T
    err0 = q0 @ np.concatenate([rng.normal(size=rank) * 0.3,
                                np.zeros(n - rank)])

    q_rot = ortho_group.rvs(n, random_state=2)
    cov1 = q_rot @ cov0 @ q_rot.T
    err1 = q_rot @ err0

    value0 = NEES(np.zeros((1, n)), -err0[None, :], [cov0])[0]
    value1 = NEES(np.zeros((1, n)), -err1[None, :], [cov1])[0]
    assert abs(value0 - value1) <= ABS_TOLERANCE

    # The incompatible classification is rotation invariant too.
    bad0 = err0 + q0[:, 3]
    bad1 = q_rot @ bad0
    assert np.isinf(NEES(np.zeros((1, n)), -bad0[None, :], [cov0])[0])
    assert np.isinf(NEES(np.zeros((1, n)), -bad1[None, :], [cov1])[0])


# ---------------------------------------------------------------------------
# Batch resilience: mixed degenerate / valid entries all return results.
# ---------------------------------------------------------------------------

def test_nees_mixed_batch_returns_every_entry():
    cov_pd = np.diag([0.5, 0.5, 1.0])
    cov_sing = np.diag([0.1, 0.2, 0.0])
    q = ortho_group.rvs(3, random_state=3)
    cov_sing_rot = q @ cov_sing @ q.T

    errs = np.array([
        [0.1, -0.1, 0.0],          # PD covariance
        [0.03, -0.05, 0.0],        # singular, in constraint subspace
        [0.2, 0.4, 0.0],           # another PD covariance
        [0.0, 0.0, 0.9],           # singular, constraint violation
        q @ np.array([0.1, 0.2, 0.0]),  # rotated singular, in subspace
    ])
    ps = [cov_pd, cov_sing, np.diag([1.0, 4.0, 0.25]),
          cov_sing, cov_sing_rot]

    results = NEES(np.zeros_like(errs), -errs, ps)

    assert len(results) == len(ps)
    assert all(isinstance(v, float) for v in results)
    assert np.isfinite(results[0])
    assert abs(results[1] - 0.03 ** 2 / 0.1 - (-0.05) ** 2 / 0.2) \
        <= ABS_TOLERANCE
    assert np.isfinite(results[2])
    assert np.isinf(results[3])
    assert np.isfinite(results[4])


def test_nees_singular_first_entry_does_not_abort_batch():
    # The ordering that crashed the original implementation.
    errs = np.array([[0.1, 0.0], [0.2, 0.3]])
    ps = [np.diag([1.0, 0.0]), np.eye(2)]
    results = NEES(np.zeros_like(errs), -errs, ps)
    assert len(results) == 2
    assert abs(results[0] - 0.01) <= ABS_TOLERANCE
    assert abs(results[1] - (0.04 + 0.09)) <= ABS_TOLERANCE


def test_nees_accepts_sequence_of_vectors():
    cov = np.diag([1.0, 2.0, 0.0])
    xs = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])]
    est_xs = [np.array([0.1, -0.1, 0.0]), np.array([0.9, 1.2, 0.0])]
    results = NEES(xs, est_xs, [cov, cov])
    assert len(results) == 2
    assert abs(results[0] - 0.015) <= ABS_TOLERANCE
    assert abs(results[1] - 0.03) <= ABS_TOLERANCE
