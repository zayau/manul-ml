"""The four forecasts: baselines on hand-made tables, models on synthetic ones."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from manul_ml.features import FEATURES
from manul_ml.models import (
    DroughtSnowRule,
    SoumRate,
    boosted_model,
    logistic_model,
    make_models,
)

# Soum 1: 1 dzud in 2 winters. Soum 2: 0 dzuds in 8. National share: 0.1.
SHORT_RECORD = pd.DataFrame({"asid": [1] * 2 + [2] * 8})
SHORT_RECORD_DZUDS = [1, 0] + [0] * 8

# Row 0 has every warning sign. Row 1 sits exactly on every line, which is
# no warning. Row 2 has a missing rain value and low greenness.
SIGNS = pd.DataFrame(
    {
        "summer_rain_pct_normal": [60, 75, np.nan],
        "ndvi_pct_normal": [70, 85, 70],
        "herd_pct_10yr_mean": [150, 130, 100],
        "autumn_snow_cover_anom": [20, 10, -5],
    }
)


def test_soum_rate_pulls_a_short_record_toward_the_national_share():
    model = SoumRate().fit(SHORT_RECORD, SHORT_RECORD_DZUDS)

    risk = model.predict_proba(pd.DataFrame({"asid": [1, 99]}))[:, 1]

    # Soum 1: (1 + 5 x 0.1) / (2 + 5). Soum 99 was never seen: the national 0.1.
    assert risk == pytest.approx([1.5 / 7, 0.1])


def test_points_count_each_sign_and_a_line_or_a_missing_value_adds_none():
    assert DroughtSnowRule().points(SIGNS).tolist() == [4, 0, 1]


def test_a_sign_without_its_feature_is_skipped():
    without_snow = SIGNS.drop(columns="autumn_snow_cover_anom")

    assert DroughtSnowRule().points(without_snow).tolist() == [3, 0, 1]


def test_the_rule_learns_the_dzud_share_for_each_number_of_signs():
    # Two dry summers (1 sign each), one of them a dzud; two normal ones.
    X = pd.DataFrame({"summer_rain_pct_normal": [60, 60, 100, 100]})

    rule = DroughtSnowRule().fit(X, [1, 0, 0, 0])

    assert rule.predict_proba(X)[:, 1].tolist() == [0.5, 0.5, 0.0, 0.0]
    # 2 signs never happened in training, so they get the national share.
    two_signs = pd.DataFrame({"summer_rain_pct_normal": [60], "ndvi_pct_normal": [70]})
    assert rule.predict_proba(two_signs)[:, 1].tolist() == [0.25]


def test_a_clone_keeps_the_settings_and_forgets_the_training():
    trained = SoumRate(prior_winters=3).fit(SHORT_RECORD, SHORT_RECORD_DZUDS)

    fresh = clone(trained)

    assert fresh.prior_winters == 3
    assert not hasattr(fresh, "rates_")


ZONES = ["Desert zone", "Steppe zone", "Mountain taiga belt"]


def synthetic(rows: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Random soum-winters with dzuds planted after dry summers.

    Every feature is random, 20% of NDVI is missing and the zone is a
    category, as in the real table. A summer under 60% of normal rain brings
    a dzud 70% of the time; any other summer, 5%.
    """
    rng = np.random.default_rng(seed)
    numbers = [feature for feature in FEATURES if feature != "zone"]
    X = pd.DataFrame({feature: rng.uniform(0, 200, rows) for feature in numbers})
    X["asid"] = rng.integers(1000, 10_000, rows)
    X["zone"] = pd.Categorical(rng.choice(ZONES, rows), categories=ZONES)
    X.loc[rng.random(rows) < 0.2, "ndvi_pct_normal"] = np.nan
    dry = X["summer_rain_pct_normal"] < 60
    y = (rng.random(rows) < np.where(dry, 0.7, 0.05)).astype(int)
    return X, y


@pytest.mark.parametrize("make_model", [logistic_model, boosted_model])
def test_the_models_find_dzuds_planted_after_dry_summers(make_model):
    X_train, y_train = synthetic(2000, seed=0)
    X_test, y_test = synthetic(2000, seed=1)

    risk = make_model(FEATURES).fit(X_train, y_train).predict_proba(X_test)[:, 1]

    assert roc_auc_score(y_test, risk) > 0.75
    assert ((risk >= 0) & (risk <= 1)).all()


@pytest.mark.parametrize("make_model", [logistic_model, boosted_model])
def test_the_models_ignore_the_soum_code(make_model):
    X, y = synthetic(2000, seed=0)
    model = make_model(FEATURES).fit(X, y)

    shifted = X.assign(asid=X["asid"] + 1000)

    np.testing.assert_array_equal(model.predict_proba(shifted), model.predict_proba(X))


@pytest.mark.parametrize("make_model", [logistic_model, boosted_model])
def test_a_zone_never_seen_in_training_still_gets_a_risk(make_model):
    # Holding out an aimag could take away every soum of a zone. Today the
    # Mountain taiga belt is in 3 aimags, but the models shouldn't depend on it.
    X, y = synthetic(2000, seed=0)
    taiga = X["zone"] == "Mountain taiga belt"

    model = make_model(FEATURES).fit(X[~taiga], y[~taiga])

    risk = model.predict_proba(X[taiga])[:, 1]
    assert ((risk >= 0) & (risk <= 1)).all()


def test_the_logistic_weights_can_be_read_by_name():
    X, y = synthetic(2000, seed=0)

    model = logistic_model(FEATURES).fit(X, y)

    names = model[:-1].get_feature_names_out()
    assert "log__herd_su_per_km2" in names
    assert "zone__zone_Desert zone" in names
    assert not any("missingindicator_" in name for name in names)


def test_every_forecast_can_be_cloned():
    models = make_models(FEATURES)

    assert list(models) == [
        "soum_rate",
        "drought_snow_rule",
        "logistic",
        "boosted_trees",
    ]
    for model in models.values():
        # clone raises if a model can't be rebuilt from its settings.
        clone(model)
