"""Booth backfill allocation.

The approved Probit run estimates, for every candidate, the linear predictor
behind ``standby_probability``. A booth only changes how long the candidate
needs to unload there, so the fill probability for a (candidate, booth) pair is
the same Probit evaluated at that candidate's features with the booth's
``unload_minutes`` substituted in.

Allocation is a maximum-weight bipartite matching: one person, one booth,
maximizing the total fill probability. Signed assignments are locked and are
treated as fixed when a re-allocation runs after a booth is reclaimed.
"""
from math import erf, sqrt

from scipy.optimize import linear_sum_assignment

from src.domain.numeric import number

# Column order used by src.domain.algorithm when fitting the Probit.
FEATURE_COLUMNS = ("confirmation_age_days", "past_occupancy", "unload_minutes")
UNLOAD_INDEX = FEATURE_COLUMNS.index("unload_minutes")


def normal_cdf(value):
    """Standard normal CDF (the Probit link)."""
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _standardize(value, mean, scale):
    return (value - mean) / scale


def fill_probability(base_features, booth_unload, scaler, coefficients):
    """Probit probability for one candidate at one booth.

    ``base_features`` are the candidate's own features from the approved run's
    observation batch. Only unloading changes per booth. ``coefficients`` is
    the fitted Probit's ``[intercept, ...FEATURE_COLUMNS]`` vector and
    ``scaler`` holds the per-feature ``mean``/``scale`` used at fit time.
    """
    features = [
        booth_unload if index == UNLOAD_INDEX else base_features[index]
        for index in range(len(FEATURE_COLUMNS))
    ]
    linear = coefficients[0]
    for index, value in enumerate(features):
        standardized = _standardize(value, scaler["mean"][index], scaler["scale"][index])
        linear += coefficients[index + 1] * standardized
    return number(normal_cdf(linear))


def probability_matrix(candidates, booths, scaler, coefficients):
    """Rows follow candidates, columns follow booths."""
    return [
        [fill_probability(candidate["features"], booth["unload_minutes"], scaler, coefficients)
         for booth in booths]
        for candidate in candidates
    ]


def best_matching(matrix):
    """Maximum-total-probability assignment of candidates to booth columns.

    Returns ``(pairs, total)`` where ``pairs`` is a list of
    ``(candidate_index, booth_index, probability)`` sorted by candidate index.
    Fewer booths than candidates (or vice versa) leaves the surplus unmatched.
    """
    if not matrix or not matrix[0]:
        return [], 0.0
    # linear_sum_assignment minimizes; negate the probabilities to maximize.
    cost = [[-probability for probability in row] for row in matrix]
    row_indices, col_indices = linear_sum_assignment(cost)
    pairs = sorted(
        ((int(row), int(col), matrix[row][col]) for row, col in zip(row_indices, col_indices)),
        key=lambda item: item[0],
    )
    total = number(sum(probability for _, _, probability in pairs))
    return pairs, total


def reallocate(matrix, candidate_ids, booth_ids, locked):
    """Re-match using only free booths and displaced/unsigned candidates.

    ``locked`` maps ``candidate_id -> booth_id`` for signed assignments that
    must not move. Locked booths and locked candidates are removed from the
    matching problem; everything else is re-optimized over the remaining
    booths. Returns a dict keyed by candidate id with either a booth id and
    probability, or ``None`` when the candidate stays unmatched.
    """
    locked_candidates = set(locked)
    locked_booths = set(locked.values())
    free_candidate_positions = [
        index for index, candidate_id in enumerate(candidate_ids) if candidate_id not in locked_candidates
    ]
    free_booth_positions = [
        index for index, booth_id in enumerate(booth_ids) if booth_id not in locked_booths
    ]

    submatrix = [
        [matrix[candidate_pos][booth_pos] for booth_pos in free_booth_positions]
        for candidate_pos in free_candidate_positions
    ]
    pairs, _total = best_matching(submatrix)

    result = {candidate_id: None for candidate_id in candidate_ids if candidate_id not in locked_candidates}
    for sub_row, sub_col, probability in pairs:
        candidate_pos = free_candidate_positions[sub_row]
        booth_pos = free_booth_positions[sub_col]
        result[candidate_ids[candidate_pos]] = (booth_ids[booth_pos], probability)
    return result
