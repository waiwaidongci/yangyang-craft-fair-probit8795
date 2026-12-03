"""The booth allocation model must be the same Probit as the approved run.

Rebuilding each pending row's probability at its own unloading time has to match
the published ``standby_probability`` up to stored-coefficient rounding. This
guards the assumption that only ``unload_minutes`` changes between booths.
"""
from src.domain import algorithm, booths
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows


def test_rebuilt_probability_matches_published_standby_probability():
    rows = sample_rows()
    result = algorithm.evaluate(rows, Parameters())
    diagnostics = result["diagnostics"]
    scaler = diagnostics["feature_scaler"]
    assert scaler["columns"] == list(algorithm.COLUMNS)
    coefficients = [
        diagnostics["standardized_coefficients"]["intercept"],
        *[diagnostics["standardized_coefficients"][column] for column in algorithm.COLUMNS],
    ]
    pending = {row["id"]: row for row in rows if not row["observed"]}
    assert result["records"], "the fixture must include pending rows"
    for record in result["records"]:
        source = pending[record["id"]]
        base_features = [source[column] for column in algorithm.COLUMNS]
        rebuilt = booths.fill_probability(
            base_features, source["unload_minutes"], scaler, coefficients)
        assert abs(rebuilt - record["standby_probability"]) <= 2e-6


def test_probability_responds_to_unload_in_the_fitted_direction():
    rows = sample_rows()
    diagnostics = algorithm.evaluate(rows, Parameters())["diagnostics"]
    scaler = diagnostics["feature_scaler"]
    coefficients = [
        diagnostics["standardized_coefficients"]["intercept"],
        *[diagnostics["standardized_coefficients"][column] for column in algorithm.COLUMNS],
    ]
    unload_coefficient = diagnostics["standardized_coefficients"]["unload_minutes"]
    base = [rows[0][column] for column in algorithm.COLUMNS]
    short = booths.fill_probability(base, 10.0, scaler, coefficients)
    long = booths.fill_probability(base, 140.0, scaler, coefficients)
    if unload_coefficient >= 0:
        assert long > short
    else:
        assert short > long
    assert 0.0 <= short <= 1.0 and 0.0 <= long <= 1.0
