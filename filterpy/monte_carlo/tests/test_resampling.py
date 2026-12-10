# -*- coding: utf-8 -*-
"""Copyright 2015 Roger R Labbe Jr.

FilterPy library.
http://github.com/rlabbe/filterpy

Documentation at:
https://filterpy.readthedocs.org

Supporting book at:
https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python

This is licensed under an MIT license. See the readme.MD file
for more information.
"""

from __future__ import division

import numpy as np
import pytest

from filterpy.monte_carlo.resampling import (
    ConditionalResamplingError,
    conditional_resample,
    conditional_systematic_resample,
    residual_resample,
    systematic_resample)


ITERS = 10000


def _conditioned_law(weights, pairs):
    """Analytic joint law of the conditioned systematic resample.

    Independent of the implementation: enumerate the shared offsets that
    satisfy every relation and bucket them by the resulting index vector.
    """

    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    n = w.size
    cumulative = np.cumsum(w)
    cumulative[-1] = 1.0

    lower, upper = 0.0, 1.0
    for descendant, ancestor in pairs:
        before = cumulative[ancestor - 1] if ancestor > 0 else 0.0
        after = cumulative[ancestor]
        lower = max(lower, n * before - descendant)
        upper = min(upper, n * after - descendant)
    assert upper > lower

    # Split the admissible offset interval at every ancestor boundary so
    # each piece maps to exactly one index vector.
    cuts = {lower, upper}
    for boundary in cumulative[:-1]:
        for descendant in range(n):
            cut = n * boundary - descendant
            if lower < cut < upper:
                cuts.add(cut)
    cuts = sorted(cuts)

    law = {}
    for left, right in zip(cuts[:-1], cuts[1:]):
        u = 0.5 * (left + right)
        positions = (u + np.arange(n)) / n
        indexes = tuple(int(x) for x in
                        np.searchsorted(cumulative, positions, side='right'))
        for descendant, ancestor in pairs:
            assert indexes[descendant] == ancestor
        law[indexes] = law.get(indexes, 0.0) + (right - left)
    total = sum(law.values())
    return {key: value / total for key, value in law.items()}


def test_conditional_keeps_descendant_ancestor():
    np.random.seed(1)
    weights = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    n = weights.size
    cumulative = np.cumsum(weights / weights.sum())
    cumulative[-1] = 1.0
    for descendant in range(n):
        for ancestor in range(n):
            before = cumulative[ancestor - 1] if ancestor > 0 else 0.0
            after = cumulative[ancestor]
            if min(1.0, n * after - descendant) <= max(0.0,
                                                       n * before - descendant):
                # This relation has probability zero and must be rejected.
                with pytest.raises((ConditionalResamplingError, ValueError)):
                    conditional_systematic_resample(
                        weights, descendant=descendant, ancestor=ancestor)
                continue
            indexes = conditional_systematic_resample(
                weights, descendant=descendant, ancestor=ancestor)
            assert len(indexes) == n
            assert indexes[descendant] == ancestor
            assert np.all(indexes >= 0) and np.all(indexes < n)


def test_conditional_matches_exact_joint_law(monkeypatch):
    # Drive the sampler with a dense deterministic sweep of its shared
    # offset instead of random draws; the resulting histogram must match the
    # analytic conditional law to far below the required 1e-3.
    import filterpy.monte_carlo.resampling as resampling

    grid = np.arange(100000) + 0.5
    state = {'i': 0}

    def sweep():
        value = grid[state['i'] % grid.size] / grid.size
        state['i'] += 1
        return value

    monkeypatch.setattr(resampling, 'random', sweep)

    for pairs in ([(1, 2)], [(0, 1)], [(0, 0), (1, 2)]):
        law = _conditioned_law([0.2, 0.3, 0.5], pairs)
        state['i'] = 0
        counts = {}
        samples = 100000
        for _ in range(samples):
            indexes = resampling.conditional_systematic_resample(
                [0.2, 0.3, 0.5], condition=pairs)
            for descendant, ancestor in pairs:
                assert indexes[descendant] == ancestor
            key = tuple(int(x) for x in indexes)
            counts[key] = counts.get(key, 0) + 1.0
        for key in set(law) | set(counts):
            assert abs(counts.get(key, 0.0) / samples - law.get(key, 0.0)) < 1e-3


def test_conditional_law_is_exact_by_construction():
    # Every admissible offset must map to the same index vector the sampler
    # produces, and the sampler's offsets must cover the full admissible
    # interval, so its law is the analytic law exactly (no rejection bias).
    w = [0.2, 0.3, 0.5]
    pairs = [(1, 2)]
    law = _conditioned_law(w, pairs)
    assert abs(sum(law.values()) - 1.0) < 1e-12   # normalized conditional law
    support = np.linspace(0.5, 1.0, 5001, endpoint=False) + 1e-6
    seen = set()
    for u in support:
        positions = (u + np.arange(3)) / 3
        cumulative = np.cumsum(np.asarray(w, dtype=float))
        cumulative /= cumulative[-1]
        cumulative[-1] = 1.0
        seen.add(tuple(int(x) for x in np.searchsorted(
            cumulative, positions, side='right')))
    assert seen == set(law)


def test_conditional_zero_probability_rejected():
    # The only atom has zero weight, so it cannot be any descendant's
    # ancestor.
    with pytest.raises((ConditionalResamplingError, ValueError)):
        conditional_systematic_resample([1.0, 0.0], descendant=0, ancestor=1)
    with pytest.raises((ConditionalResamplingError, ValueError)):
        conditional_systematic_resample([0.0, 1.0], descendant=1, ancestor=0)
    # Out-of-range indices are rejected too.
    with pytest.raises(ValueError):
        conditional_systematic_resample([0.5, 0.5], descendant=2, ancestor=0)


def test_conditional_tiny_but_legal_condition_terminates():
    weights = [1e-9, 1.0 - 1e-9]
    for _ in range(100):
        indexes = conditional_systematic_resample(
            weights, descendant=0, ancestor=0)
        assert indexes[0] == 0
        assert len(indexes) == 2


def test_plain_systematic_unchanged_without_condition():
    weights = [0.2, 0.3, 0.5]
    np.random.seed(20)
    plain = [tuple(systematic_resample(weights)) for _ in range(500)]
    np.random.seed(20)
    no_condition = [tuple(conditional_systematic_resample(weights))
                    for _ in range(500)]
    assert plain == no_condition


def test_conditional_resample_alias():
    assert conditional_resample is conditional_systematic_resample


def test_conditional_ancestor_only_retained():
    np.random.seed(2)
    weights = [0.2, 0.3, 0.5]
    for _ in range(2000):
        indexes = conditional_systematic_resample(weights, ancestor=1)
        assert np.any(indexes == 1)


def test_conditional_accepts_multiple_pairs_and_aliases():
    weights = [0.2, 0.3, 0.5]
    indexes = conditional_systematic_resample(weights, condition=[(0, 0),
                                                                 (1, 2)])
    assert indexes[0] == 0 and indexes[1] == 2
    assert conditional_systematic_resample(
        weights, condition={1: 2})[1] == 2
    assert conditional_systematic_resample(
        weights, condition={'descendant': 1, 'ancestor': 2})[1] == 2
    np.random.seed(3)
    indexes = systematic_resample(weights, descendant=1, ancestor=2)
    assert indexes[1] == 2
    np.random.seed(3)
    indexes = systematic_resample(weights, child=1, parent=2)
    assert indexes[1] == 2
    np.random.seed(3)
    indexes = systematic_resample(weights, k=1, a=2)
    assert indexes[1] == 2
    # The canonical ancestor-only spelling keeps the ancestor alive.
    np.random.seed(3)
    assert np.any(systematic_resample(weights, 1) == 1)


def test_conditional_conflicting_pairs_rejected():
    weights = [0.2, 0.3, 0.5]
    with pytest.raises(ValueError):
        conditional_systematic_resample(weights, condition=[(1, 0), (1, 2)])


def test_conditional_rejects_bad_indices_and_weights():
    with pytest.raises(ValueError):
        conditional_systematic_resample([0.5, 0.5], descendant=2, ancestor=0)
    with pytest.raises(ValueError):
        conditional_systematic_resample([0.5, -0.5], descendant=0, ancestor=0)
    with pytest.raises(ValueError):
        conditional_systematic_resample([0.0, 0.0], descendant=0, ancestor=0)



def test_residual_resample_uniform():
    N = 100
    weights = np.full(N, 1./N)
    indexes = residual_resample(weights)

    assert len(indexes) == N
    assert np.all(indexes >= 0) and np.all(indexes < N)
    # uniform weights give each particle floor(N*w) == 1 deterministic copy
    assert np.array_equal(np.sort(indexes), np.arange(N))


def test_residual_resample_skewed():
    # N=3, weights [0.9, 0.09, 0.01]: particles 0 gets 2 deterministic copies,
    # the last slot is drawn from the residual mass [0.7, 0.27, 0.03].
    # With the old bug (residual = w - num_copies) the residuals go negative,
    # the cumulative sum is not sorted, and particles 1 and 2 are never drawn.
    np.random.seed(42)
    weights = [0.9, 0.09, 0.01]
    counts = np.zeros(3)
    for _ in range(ITERS):
        indexes = residual_resample(weights)
        for i in indexes:
            counts[i] += 1

    means = counts / ITERS
    assert 2.55 < means[0] < 2.85   # expected 2.7
    assert 0.22 < means[1] < 0.32   # expected 0.27
    assert 0.02 < means[2] < 0.04   # expected 0.03
