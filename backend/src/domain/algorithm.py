"""Score pending maker stalls for the day-of-market standby call sheet."""

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.domain.numeric import matrix, number


COLUMNS = ("confirmation_age_days", "past_occupancy", "unload_minutes")


def fit_probabilities(features, labels, history, prediction):
    scale = StandardScaler().fit(features[history])
    training = sm.add_constant(scale.transform(features[history]), has_constant="add")
    target = sm.add_constant(scale.transform(features[prediction]), has_constant="add")
    family = sm.families.Binomial(link=sm.families.links.Probit())
    # Leave the base call rate unpenalized. Regularization controls small samples.
    model = sm.GLM(labels[history], training, family=family).fit_regularized(
        alpha=np.array([0.0, 0.02, 0.02, 0.02]), L1_wt=0
    )
    return model.predict(target), model.params, scale


def evaluate(rows, params):
    rows = sorted(rows, key=lambda row: row["id"])
    features = matrix(rows, COLUMNS)
    target = matrix(rows, ["needs_standby"]).ravel().astype(int)
    historical = np.array([i for i, row in enumerate(rows) if row["observed"]], dtype=int)
    pending = np.array([i for i, row in enumerate(rows) if not row["observed"]], dtype=int)
    if len(historical) < 24 or min(np.bincount(target[historical], minlength=2)) < 8:
        raise ValueError("Include completed stalls with at least eight examples of each standby outcome.")
    train, validation = train_test_split(
        historical, test_size=0.3, random_state=87, stratify=target[historical]
    )
    holdout, coefficients, holdout_scaler = fit_probabilities(features, target, train, validation)
    output_rows = validation
    predictions = holdout
    scaler = holdout_scaler
    if pending.size:
        output_rows = pending
        predictions, coefficients, scaler = fit_probabilities(features, target, historical, pending)

    records = []
    for i, probability in zip(output_rows, predictions):
        border = abs(probability - params.notify_probability) <= 0.13
        callback = bool(probability >= params.notify_probability)
        records.append({
            "id": rows[i]["id"], "standby_probability": number(probability),
            "hold_unload_minutes": int(np.ceil(rows[i]["unload_minutes"] / 5) * 5) if callback else 0,
            "queue": "confirm_with_vendor" if border else ("call_standby" if callback else "keep_assignment"),
            "review": bool(border),
        })

    return {
        "metrics": {"holdout_auc": number(roc_auc_score(target[validation], holdout)),
                    "holdout_brier": number(brier_score_loss(target[validation], holdout))},
        "diagnostics": {"holdout_count": len(validation), "release_source": "pending" if pending.size else "holdout",
                        "notify_probability": params.notify_probability,
                        "standardized_coefficients": dict(zip(("intercept", *COLUMNS), map(number, coefficients))),
                        "feature_scaler": {"columns": list(COLUMNS),
                                           "mean": [number(value) for value in scaler.mean_],
                                           "scale": [number(value) for value in scaler.scale_]}},
        "records": records,
    }
