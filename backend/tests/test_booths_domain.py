"""Pure-domain tests for booth allocation: probability, matching, re-allocation."""
import itertools
import math
import random

import pytest

from src.domain import booths


SCALER = {"mean": [10.0, 0.5, 50.0], "scale": [5.0, 0.2, 25.0]}
# intercept + one coefficient per feature column.
COEFFICIENTS = [-0.2, 0.3, 0.8, -0.4]


def test_fill_probability_is_probit_and_changes_only_with_unload():
    features = [12.0, 0.6, 55.0]
    first = booths.fill_probability(features, 40.0, SCALER, COEFFICIENTS)
    second = booths.fill_probability(features, 80.0, SCALER, COEFFICIENTS)
    # Unloading has a negative coefficient, so longer unloading lowers the probability.
    assert first > second
    assert 0.0 < second < first < 1.0
    # The same unloading time reproduces the same value regardless of call order.
    assert booths.fill_probability(features, 40.0, SCALER, COEFFICIENTS) == first


def test_fill_probability_matches_manual_probit():
    features = [10.0, 0.5, 0.0]  # base features sit at the scaler means
    unload = 75.0
    expected_linear = COEFFICIENTS[0] + COEFFICIENTS[booths.UNLOAD_INDEX + 1] * (
        (unload - SCALER["mean"][booths.UNLOAD_INDEX]) / SCALER["scale"][booths.UNLOAD_INDEX]
    )
    expected = 0.5 * (1.0 + math.erf(expected_linear / math.sqrt(2.0)))
    assert booths.fill_probability(features, unload, SCALER, COEFFICIENTS) == pytest.approx(
        round(expected, 6)
    )


def test_probability_matrix_shape():
    candidates = [{"id": "a", "features": [10.0, 0.5, 50.0]},
                  {"id": "b", "features": [20.0, 0.7, 30.0]}]
    booth_list = [{"id": "b1", "unload_minutes": 20.0}, {"id": "b2", "unload_minutes": 90.0}]
    matrix = booths.probability_matrix(candidates, booth_list, SCALER, COEFFICIENTS)
    assert len(matrix) == 2 and all(len(row) == 2 for row in matrix)


def test_best_matching_is_one_person_one_booth_and_maximizes_total():
    # Two candidates, two booths. Candidate 0 strongly prefers booth 0.
    matrix = [
        [0.90, 0.10],
        [0.80, 0.70],
    ]
    pairs, total = booths.best_matching(matrix)
    chosen = {candidate: booth for candidate, booth, _ in pairs}
    assert chosen == {0: 0, 1: 1}
    assert total == pytest.approx(round(0.90 + 0.70, 6))
    # Every candidate and booth appears at most once.
    candidate_positions = [pair[0] for pair in pairs]
    booth_positions = [pair[1] for pair in pairs]
    assert len(set(candidate_positions)) == len(candidate_positions)
    assert len(set(booth_positions)) == len(booth_positions)


def test_best_matching_prefers_higher_total_even_when_greedy_would_fail():
    # Greedy assignment of candidate 0 to its best booth (0.9 at booth 0) is fine here,
    # but construct a case where the globally optimal choice crosses preferences.
    matrix = [
        [0.60, 0.59],
        [0.01, 0.58],
    ]
    pairs, total = booths.best_matching(matrix)
    chosen = {candidate: booth for candidate, booth, _ in pairs}
    # Optimal: candidate 0 -> booth 0 (0.60), candidate 1 -> booth 1 (0.58) = 1.18
    assert chosen == {0: 0, 1: 1}
    assert total == pytest.approx(1.18)


def test_best_matching_handles_more_candidates_than_booths():
    matrix = [
        [0.50],
        [0.90],
        [0.20],
    ]
    pairs, total = booths.best_matching(matrix)
    assert len(pairs) == 1  # only one booth
    assert pairs[0][0] == 1 and pairs[0][1] == 0  # highest-probability candidate wins
    assert total == pytest.approx(0.90)


def test_best_matching_handles_more_booths_than_candidates():
    matrix = [[0.50, 0.90, 0.10]]
    pairs, total = booths.best_matching(matrix)
    assert len(pairs) == 1
    assert pairs[0][1] == 1  # candidate takes the best booth


def test_best_matching_empty_inputs():
    assert booths.best_matching([]) == ([], 0.0)
    assert booths.best_matching([[]]) == ([], 0.0)


def _brute_force_optimum(matrix):
    """Enumerate every injective candidate->booth assignment and keep the max total."""
    n_candidates = len(matrix)
    n_booths = len(matrix[0])
    k = min(n_candidates, n_booths)
    best_total = -1.0
    for chosen_candidates in itertools.combinations(range(n_candidates), k):
        for chosen_booths in itertools.permutations(range(n_booths), k):
            total = sum(matrix[candidate][booth]
                        for candidate, booth in zip(chosen_candidates, chosen_booths))
            best_total = max(best_total, total)
    return round(best_total, 6)


@pytest.mark.parametrize("seed", range(20))
def test_best_matching_matches_brute_force_optimum(seed):
    rng = random.Random(seed)
    n_candidates = rng.randint(1, 5)
    n_booths = rng.randint(1, 5)
    matrix = [[round(rng.random(), 4) for _ in range(n_booths)] for _ in range(n_candidates)]
    _pairs, total = booths.best_matching(matrix)
    assert total == pytest.approx(_brute_force_optimum(matrix))


def test_reallocate_keeps_signed_assignments_locked():
    candidate_ids = ["c1", "c2", "c3", "c4"]
    booth_ids = ["B1", "B2", "B3"]
    matrix = [
        [0.95, 0.20, 0.10],  # c1
        [0.90, 0.85, 0.10],  # c2
        [0.10, 0.80, 0.70],  # c3
        [0.05, 0.40, 0.60],  # c4
    ]
    # c1 signed for B1 and c2 signed for B2: both booths and candidates are frozen.
    locked = {"c1": "B1", "c2": "B2"}
    result = booths.reallocate(matrix, candidate_ids, booth_ids, locked)
    # Locked candidates are absent from the re-allocation result.
    assert "c1" not in result and "c2" not in result
    # Only B3 remains free, so at most one of c3/c4 gets it; the other is unmatched.
    free_outcomes = {candidate: outcome for candidate, outcome in result.items()}
    assigned = {candidate: outcome for candidate, outcome in free_outcomes.items() if outcome}
    assert len(assigned) == 1
    (candidate, (booth, probability)) = next(iter(assigned.items()))
    assert booth == "B3"
    # c3 has the higher B3 probability and should win it.
    assert candidate == "c3"
    assert probability == pytest.approx(0.70)
    assert result["c4"] is None


def test_reallocate_after_displacement_returns_candidate_to_pool():
    candidate_ids = ["c1", "c2"]
    booth_ids = ["B1", "B2"]
    matrix = [
        [0.90, 0.30],
        [0.80, 0.70],
    ]
    # c1 was signed at B1; B2 is reclaimed so c2 is displaced into the pool.
    locked = {"c1": "B1"}
    result = booths.reallocate(matrix, candidate_ids, booth_ids, locked)
    assert "c1" not in result
    # c2 can only be offered the remaining free booth B2.
    assert result["c2"] == ("B2", pytest.approx(0.70))


def test_reallocate_with_no_free_booths_marks_everyone_unmatched():
    candidate_ids = ["c1", "c2"]
    booth_ids = ["B1"]
    matrix = [[0.9], [0.8]]
    result = booths.reallocate(matrix, candidate_ids, booth_ids, {"c1": "B1"})
    assert result == {"c2": None}
