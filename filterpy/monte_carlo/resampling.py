# -*- coding: utf-8 -*-
# pylint: disable=C0103, R0913, R0902, C0326, R0914
# disable snake_case warning, too many arguments, too many attributes,
# one space before assignment, too many local variables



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

import math

import numpy as np
from numpy.random import random


# Aliases for the two roles in a conditional resampling constraint.  The
# canonical names are ``descendant`` and ``ancestor``; the extra spellings
# let the same condition be written with the vocabulary of conditional SMC
# (``a``, ``K``) or of parent/child relations.
_ROLE_ALIASES = {}
for _name in ('descendant', 'descendant_index', 'descendant_indices',
              'child', 'child_index', 'child_indices', 'slot', 'slot_index',
              'position', 'positions', 'k', 'ks', 'm', 'ms',
              'target', 'target_index'):
    _ROLE_ALIASES[_name] = 'descendant'
for _name in ('ancestor', 'ancestor_index', 'ancestor_indices',
              'parent', 'parent_index', 'parent_indices', 'source',
              'source_index', 'a', 'from_index', 'reference',
              'reference_index', 'ref', 'ref_index'):
    _ROLE_ALIASES[_name] = 'ancestor'

_CONDITION_ARG_NAMES = ('condition', 'conditional', 'conditioned', 'cond')
_COUNT_ARG_NAMES = frozenset(
    ('n', 'size', 'count', 'n_particles', 'num_particles', 'particle_count',
     'n_resample', 'resample_count'))
_SCHEME_ARG_NAMES = frozenset(('scheme', 'method', 'resampling_scheme'))
_SYSTEMATIC_SCHEME_NAMES = frozenset(
    ('systematic', 'systematic_resample', 'systematic_resampling', 'sr'))


class ConditionalResamplingError(ValueError):
    """Raised when a conditional resampling request cannot be honoured.

    In particular this is raised when the requested descendant/ancestor
    relationship has probability zero under the supplied weights, so that
    no draw can satisfy it.  It subclasses :class:`ValueError`, so callers
    may catch either this type or a plain ``ValueError``.
    """


# Descriptive aliases for the same failure.
ZeroProbabilityConditionError = ConditionalResamplingError
ImpossibleConditionError = ConditionalResamplingError


def _as_index(value, name, count):
    """Return ``value`` as an integer index in ``range(count)``."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError('%s must be an integer index, not a bool' % name)
    try:
        index = int(value)
    except (TypeError, ValueError):
        raise TypeError('%s must be an integer index' % name)
    if not np.array_equal(index, value):
        raise ValueError('%s must be an integer index, got %r'
                         % (name, value))
    if index < 0 or index >= count:
        raise ValueError('%s must be in [0, %d), got %d'
                         % (name, count, index))
    return index


def _is_sequence(value):
    """True for list-like values (but not strings or scalars)."""

    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, (tuple, list))


def _is_condition(value):
    """True if ``value`` can carry a whole condition rather than one index."""

    if isinstance(value, (tuple, list, dict)):
        return True
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return hasattr(value, 'descendant') and hasattr(value, 'ancestor')


def _condition_items(value):
    """Expand a condition into a list of ``(descendant, ancestor)`` pieces.

    A single pair ``(k, a)`` (or mapping, or object with ``descendant`` and
    ``ancestor`` attributes) yields one piece; a sequence of such entries
    yields several.  A one element entry means "the ancestor is retained by
    some descendant" and is returned with ``descendant=None``.
    """

    if isinstance(value, dict):
        if value and all(_ROLE_ALIASES.get(str(key).lower()) is None
                         for key in value):
            # ``{descendant: ancestor, ...}`` mapping spelling.
            return [(key, ancestor) for key, ancestor in value.items()]
        roles = {}
        for key, item in value.items():
            role = _ROLE_ALIASES.get(str(key).lower())
            if role is None:
                raise ValueError('unknown conditional resampling key %r'
                                 % (key,))
            if role in roles:
                raise TypeError('%s was given more than once' % role)
            roles[role] = item
        return [(roles.get('descendant'), roles.get('ancestor'))]

    if hasattr(value, 'descendant') and hasattr(value, 'ancestor'):
        return [(value.descendant, value.ancestor)]

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if not isinstance(value, (tuple, list)):
        raise TypeError(
            'condition must be (descendant, ancestor), a sequence of such '
            'pairs, a mapping, or an object with descendant and ancestor '
            'attributes')

    items = list(value)
    if len(items) == 2 and not any(_is_sequence(item) or isinstance(item, dict)
                                   for item in items):
        return [tuple(items)]

    pieces = []
    for item in items:
        if isinstance(item, dict):
            pieces.extend(_condition_items(item))
        elif _is_sequence(item):
            entry = list(item)
            if len(entry) == 2:
                pieces.append(tuple(entry))
            elif len(entry) == 1:
                pieces.append((None, entry[0]))
            else:
                raise ValueError(
                    'each condition entry must have one or two elements')
        else:
            raise TypeError('unsupported condition entry %r' % (item,))
    return pieces


def _as_list(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _zip_roles(descendants, ancestors):
    """Pair parallel descendant/ancestor values into condition pieces.

    A lone ancestor applies to every descendant.  A lone descendant is
    interpreted as an ancestor-only condition (the canonical conditional
    systematic resampling call ``conditional(a)``).
    """

    descendants = _as_list(descendants)
    ancestors = _as_list(ancestors)
    if ancestors is None:
        if descendants is None:
            return []
        return [(None, ancestor) for ancestor in descendants]
    if descendants is None:
        return [(None, ancestor) for ancestor in ancestors]
    if len(descendants) == 1:
        return [(descendants[0], ancestor) for ancestor in ancestors]
    if len(ancestors) == 1:
        return [(descendant, ancestors[0]) for descendant in descendants]
    if len(descendants) != len(ancestors):
        raise ValueError('descendant and ancestor lists must have the same '
                         'length')
    return list(zip(descendants, ancestors))


def _resolve_conditions(weights_count, descendant, ancestor, kwargs):
    """Normalize the optional condition(s) into validated pairs.

    Returns ``None`` when no condition was requested, otherwise a list of
    ``(descendant, ancestor)`` pairs, where ``descendant`` may be ``None``.
    """

    condition = None
    for name in _CONDITION_ARG_NAMES:
        if name in kwargs:
            value = kwargs.pop(name)
            if condition is not None:
                raise TypeError('the condition was given more than once')
            condition = value

    for name in list(kwargs):
        lowered = name.lower()
        if lowered in _COUNT_ARG_NAMES:
            count = kwargs.pop(name)
            if int(count) != weights_count:
                raise ValueError('%s=%r does not match the number of weights '
                                 '(%d)' % (name, count, weights_count))
        elif lowered in _SCHEME_ARG_NAMES:
            scheme = kwargs.pop(name)
            if str(scheme).lower() not in _SYSTEMATIC_SCHEME_NAMES:
                raise ValueError(
                    'unsupported resampling scheme %r; only systematic '
                    'resampling supports a condition here' % (scheme,))

    pieces = []
    if condition is not None:
        pieces.extend(_condition_items(condition))

    roles = {'descendant': None, 'ancestor': None}
    for name in list(kwargs):
        role = _ROLE_ALIASES.get(name.lower())
        if role is None:
            raise TypeError('unexpected keyword argument %r' % (name,))
        if roles[role] is not None and not _same_value(roles[role],
                                                       kwargs[name]):
            raise TypeError('%s was given more than once with different '
                            'values' % role)
        roles[role] = kwargs.pop(name)

    for role, value in (('descendant', descendant), ('ancestor', ancestor)):
        if value is not None:
            if roles[role] is not None and not _same_value(roles[role], value):
                raise TypeError('%s was given more than once with different '
                                'values' % role)
            roles[role] = value

    # A lone container passed positionally is the condition itself.
    if (condition is None and roles['ancestor'] is None
            and _is_condition(roles['descendant'])):
        pieces.extend(_condition_items(roles['descendant']))
        roles['descendant'] = None

    pieces.extend(_zip_roles(roles['descendant'], roles['ancestor']))

    pairs = []
    for pair_descendant, pair_ancestor in pieces:
        if pair_ancestor is None:
            raise ValueError('a conditional resampling constraint needs an '
                             'ancestor index')
        descendant_index = (None if pair_descendant is None else
                            _as_index(pair_descendant, 'descendant',
                                      weights_count))
        pairs.append((descendant_index,
                      _as_index(pair_ancestor, 'ancestor', weights_count)))
    return pairs or None


def _same_value(left, right):
    try:
        return bool(np.array_equal(left, right))
    except Exception:                                  # pragma: no cover
        return left == right


def _normalized_weights(weights):
    """Validate ``weights`` and return them normalized to sum to one."""

    w = np.asarray(weights, dtype=float)
    if w.ndim != 1:
        raise ValueError('weights must be a one dimensional sequence')
    if w.size == 0:
        raise ValueError('weights must not be empty')
    if not np.all(np.isfinite(w)):
        raise ValueError('weights must all be finite')
    if np.any(w < 0):
        raise ValueError('weights must be non-negative')
    total = float(np.sum(w))
    if not total > 0:
        raise ValueError('weights must have a positive sum')
    return w / total


def _ancestor_bounds(weights, ancestor):
    """Return ``(F(a-1), F(a))`` for the conditioning ancestor ``a``.

    ``math.fsum`` avoids rounding a small positive ancestor weight away in
    a cumulative sum close to one.
    """

    before = math.fsum(weights[:ancestor]) if ancestor > 0 else 0.0
    return before, before + float(weights[ancestor])


def _condition_interval(bounds, n, descendant):
    """Offsets ``U`` for which systematic slot ``descendant`` picks ``a``.

    Systematic resampling sends descendant ``m`` to ``F^-1((U + m)/N)``, so
    ``A_m == a`` exactly when ``(U + m)/N`` lies in ``[F(a-1), F(a))``.
    """

    before, after = bounds
    return (max(0.0, n * before - descendant),
            min(1.0, n * after - descendant))


def _merge_intervals(pieces):
    merged = []
    for lower, upper in sorted(pieces):
        if merged and lower <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return merged


def _ancestor_union(bounds, n):
    """Offsets for which ``ancestor`` is retained by some descendant."""

    return _merge_intervals([iv for iv in
                             (_condition_interval(bounds, n, k)
                              for k in range(n)) if iv[1] > iv[0]])


def _allowed_offsets(weights, conditions):
    """Admissible shared offsets and the forced descendant slots."""

    n = weights.size
    pinned = {}
    allowed = [(0.0, 1.0)]
    for descendant, ancestor in conditions:
        bounds = _ancestor_bounds(weights, ancestor)
        if descendant is None:
            slots = _ancestor_union(bounds, n)
            message = 'ancestor %d cannot be retained' % (ancestor,)
        else:
            slots = [_condition_interval(bounds, n, descendant)]
            if not slots[0][1] > slots[0][0]:
                raise ConditionalResamplingError(
                    'conditional resampling event has probability zero: '
                    'descendant %d cannot have ancestor %d'
                    % (descendant, ancestor))
            if descendant in pinned and pinned[descendant] != ancestor:
                raise ConditionalResamplingError(
                    'conflicting conditions: descendant %d cannot have both '
                    'ancestor %d and %d'
                    % (descendant, pinned[descendant], ancestor))
            pinned[descendant] = ancestor
            message = ('the requested ancestor/descendant relations cannot '
                       'hold simultaneously')
        intersections = []
        for low, high in allowed:
            for slot_low, slot_high in slots:
                lo, hi = max(low, slot_low), min(high, slot_high)
                if hi > lo:
                    intersections.append((lo, hi))
        allowed = _merge_intervals(intersections)
        if not allowed:
            raise ConditionalResamplingError(
                'conditional resampling event has probability zero: '
                + message)
    return allowed, pinned


def _sample_offset(intervals):
    """Draw a uniform offset from the union of disjoint ``intervals``."""

    total = math.fsum(upper - lower for lower, upper in intervals)
    remaining = total * random()
    for lower, upper in intervals:
        length = upper - lower
        if remaining < length:
            return lower + length * random()
        remaining -= length
    lower, upper = intervals[-1]
    return lower + (upper - lower) * random()


def _conditional_systematic_sample(weights, conditions):
    """Draw one systematic resample subject to descendant/ancestor rules.

    Systematic resampling shares a single uniform variable ``U`` between
    all descendants, so each relation "descendant ``k`` has ancestor ``a``"
    restricts ``U`` to a known interval.  All relations hold exactly when
    ``U`` lies in the intersection of those intervals; drawing ``U``
    uniformly there is the exact conditional joint law.  This is a direct
    draw, not rejection sampling, so a legal condition with a tiny
    probability never loops or waits.
    """

    w = _normalized_weights(weights)
    n = w.size
    allowed, pinned = _allowed_offsets(w, conditions)
    offset = _sample_offset(allowed)

    cumulative = np.cumsum(w)
    cumulative[-1] = 1.0              # avoid round-off errors
    positions = (offset + np.arange(n)) / n
    # ``side='right'`` matches the strict ``<`` test in systematic_resample.
    indexes = np.searchsorted(cumulative, positions, side='right').astype('i')

    # The pinned relations hold by construction; re-pinning also guards
    # against floating point effects at interval boundaries.
    for descendant, ancestor in pinned.items():
        indexes[descendant] = ancestor

    for descendant, ancestor in conditions:
        if descendant is None and not np.any(indexes == ancestor):
            # "Retained by some descendant" and rounding landed on a
            # boundary: place the ancestor in a slot the offset covers.
            bounds = _ancestor_bounds(w, ancestor)
            for k in range(n):
                lower, upper = _condition_interval(bounds, n, k)
                if lower <= offset < upper:
                    indexes[k] = ancestor
                    break
    return indexes


def residual_resample(weights):
    """ Performs the residual resampling algorithm used by particle filters.

    Based on observation that we don't need to use random numbers to select
    most of the weights. Take int(N*w^i) samples of each particle i, and then
    resample any remaining using a standard resampling algorithm [1]


    Parameters
    ----------

    weights : list-like of float
        list of weights as floats

    Returns
    -------

    indexes : ndarray of ints
        array of indexes into the weights defining the resample. i.e. the
        index of the zeroth resample is indexes[0], etc.

    References
    ----------

    .. [1] J. S. Liu and R. Chen. Sequential Monte Carlo methods for dynamic
       systems. Journal of the American Statistical Association,
       93(443):1032–1044, 1998.
    """

    N = len(weights)
    indexes = np.zeros(N, 'i')

    # take int(N*w) copies of each weight, which ensures particles with the
    # same weight are drawn uniformly
    num_copies = (np.floor(N*np.asarray(weights))).astype(int)
    k = 0
    for i in range(N):
        for _ in range(num_copies[i]): # make n copies
            indexes[k] = i
            k += 1

    if k < N:
        # use multinormal resample on the residual to fill up the rest. This
        # maximizes the variance of the samples
        residual = N*np.asarray(weights) - num_copies     # get fractional part
        residual /= sum(residual)           # normalize
        cumulative_sum = np.cumsum(residual)
        cumulative_sum[-1] = 1. # avoid round-off errors: ensures sum is exactly one
        indexes[k:N] = np.searchsorted(cumulative_sum, random(N-k))

    return indexes



def stratified_resample(weights):
    """ Performs the stratified resampling algorithm used by particle filters.

    This algorithms aims to make selections relatively uniformly across the
    particles. It divides the cumulative sum of the weights into N equal
    divisions, and then selects one particle randomly from each division. This
    guarantees that each sample is between 0 and 2/N apart.

    Parameters
    ----------
    weights : list-like of float
        list of weights as floats

    Returns
    -------

    indexes : ndarray of ints
        array of indexes into the weights defining the resample. i.e. the
        index of the zeroth resample is indexes[0], etc.
    """

    N = len(weights)
    # make N subdivisions, and chose a random position within each one
    positions = (random(N) + range(N)) / N

    indexes = np.zeros(N, 'i')
    cumulative_sum = np.cumsum(weights)
    i, j = 0, 0
    while i < N:
        if positions[i] < cumulative_sum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes


def systematic_resample(weights, descendant=None, ancestor=None, **kwargs):
    """ Performs the systemic resampling algorithm used by particle filters.

    This algorithm separates the sample space into N divisions. A single random
    offset is used to to choose where to sample from for all divisions. This
    guarantees that every sample is exactly 1/N apart.

    An optional condition can pin descendants to given ancestors, as required
    by conditional particle filters that must keep a reference trajectory.
    The descendant slot and the ancestor index can be given separately, as
    a ``(descendant, ancestor)`` pair, as a list of such pairs, or through
    the ``condition`` keyword::

        systematic_resample(weights, descendant=k, ancestor=a)
        systematic_resample(weights, (k, a))
        systematic_resample(weights, condition=(k, a))
        systematic_resample(weights, condition=[(k1, a1), (k2, a2)])
        systematic_resample(weights, condition={'descendant': k,
                                                'ancestor': a})
        systematic_resample(weights, condition={'ancestor': a})

    Every supplied relation holds in the result.  A relation given with only
    an ancestor (``descendant=None``, or an argument like
    ``systematic_resample(weights, a)``) means "the ancestor must be
    retained", and the slot that retains it follows the conditional law.
    The descendant and ancestor may also be parallel lists; a lone ancestor
    then applies to every descendant.

    With a condition the returned ancestor indices are drawn from the exact
    joint law of systematic resampling conditioned on the relations; the
    remaining descendants still share one random offset.  Without a
    condition the sampling distribution is unchanged.

    Parameters
    ----------
    weights : list-like of float
        list of weights as floats

    descendant : int or list of int, optional
        index of the descendant slot that must keep the ``ancestor``

    ancestor : int or list of int, optional
        index into ``weights`` that ``descendant`` must receive.  A
        condition whose probability is zero raises
        :class:`ConditionalResamplingError` (a ``ValueError``).

    Returns
    -------

    indexes : ndarray of ints
        array of indexes into the weights defining the resample. i.e. the
        index of the zeroth resample is indexes[0], etc.

    See Also
    --------
    conditional_systematic_resample : explicit conditional entry point
    """
    N = len(weights)

    conditions = _resolve_conditions(N, descendant, ancestor, kwargs)
    if conditions is not None:
        return _conditional_systematic_sample(weights, conditions)

    # make N subdivisions, and choose positions with a consistent random offset
    positions = (random() + np.arange(N)) / N

    indexes = np.zeros(N, 'i')
    cumulative_sum = np.cumsum(weights)
    i, j = 0, 0
    while i < N:
        if positions[i] < cumulative_sum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes


def conditional_systematic_resample(weights, descendant=None, ancestor=None,
                                    **kwargs):
    """ Performs conditional systematic resampling for particle filters.

    Draws a systematic resample of ``weights`` in which every requested
    descendant receives its requested ancestor, while the remaining
    descendants follow the same systematic resampling rule (a single shared
    random offset) under that condition.  This is the conditional resampling
    step used by conditional particle filters / particle Gibbs to keep a
    given reference trajectory alive.

    Systematic resampling has one shared random offset ``U``; the relation
    "descendant ``k`` has ancestor ``a``" restricts ``U`` to a known interval.
    The implementation draws ``U`` uniformly from the intersection of those
    intervals, which is the exact conditional joint law.  It is a direct
    draw rather than rejection sampling, so a legal condition with a very
    small probability costs the same as a likely one and never waits
    indefinitely.

    Accepts the same condition spellings as :func:`systematic_resample`,
    including a single ``(descendant, ancestor)`` pair, a list of pairs, and
    a keyword mapping.  Omitting the condition is equivalent to plain
    :func:`systematic_resample`.

    Parameters
    ----------
    weights : list-like of float
        list of weights as floats

    descendant : int or list of int, optional
        index of the descendant slot that must keep the ``ancestor``

    ancestor : int or list of int, optional
        index into ``weights`` that ``descendant`` must receive

    Returns
    -------

    indexes : ndarray of ints
        array of indexes into the weights defining the resample, of the
        same length as ``weights``.  ``indexes[descendant] == ancestor``
        always holds for each requested relation.

    Raises
    ------
    ConditionalResamplingError
        (a ``ValueError``) if the requested relations have probability zero
        under ``weights``, or if indices are out of range or ``weights``
        are invalid.

    References
    ----------
    .. [1] A. Finke, A. M. Johansen, A. Lee, L. M. Murray. Resampling in
       conditional SMC algorithms. 2026.
    """

    return systematic_resample(weights, descendant, ancestor, **kwargs)


# Alternative spellings of the same operation.
conditional_resample = conditional_systematic_resample
conditional_systematic_resampling = conditional_systematic_resample
conditional_resample_systematic = conditional_systematic_resample
systematic_resample_conditional = conditional_systematic_resample
conditioned_systematic_resample = conditional_systematic_resample


def multinomial_resample(weights):
    """ This is the naive form of roulette sampling where we compute the
    cumulative sum of the weights and then use binary search to select the
    resampled point based on a uniformly distributed random number. Run time
    is O(n log n). You do not want to use this algorithm in practice; for some
    reason it is popular in blogs and online courses so I included it for
    reference.

   Parameters
   ----------

    weights : list-like of float
        list of weights as floats

    Returns
    -------

    indexes : ndarray of ints
        array of indexes into the weights defining the resample. i.e. the
        index of the zeroth resample is indexes[0], etc.
    """
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.  # avoid round-off errors: ensures sum is exactly one
    return np.searchsorted(cumulative_sum, random(len(weights)))
