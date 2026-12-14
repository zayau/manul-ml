"""The backtest loop, checked with a spy model and a small made-up table."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from manul_ml import backtest
from manul_ml.availability import ISSUES
from manul_ml.backtest import (
    features_for,
    held_out_risk,
    run_backtest,
    walk_forward_risk,
)
from manul_ml.features import DECEMBER_ONLY_FEATURES, FEATURES, JANUARY_ONLY_FEATURES
from manul_ml.models import SoumRate
from manul_ml.scores import score

ZONES = ["Desert zone", "Steppe zone", "Mountain taiga belt"]


class TrainingSpy(ClassifierMixin, BaseEstimator):
    """A model that remembers which values of one column it trained on.

    It gives a risk of 1 to a row whose value it trained on, and 0 otherwise.
    A real model can't tell you what it trained on; this one can.
    """

    def __init__(self, column: str = "winter"):
        self.column = column

    def fit(self, X: pd.DataFrame, y) -> TrainingSpy:
        self.classes_ = np.array([0, 1])
        self.seen_ = set(X[self.column])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        seen = X[self.column].isin(self.seen_).to_numpy(dtype=float)
        return np.column_stack([1 - seen, seen])


def table(seed: int = 0) -> pd.DataFrame:
    """24 soums x 6 winters x 2 issues in 3 aimags, with dzuds after dry summers.

    Every feature is random and the zone is a category. A summer under 60%
    of normal rain brings a dzud 70% of the time; any other, 5%. The deaths
    label is unknown everywhere, and the November rows have no autumn snow.
    """
    rng = np.random.default_rng(seed)
    soum_winters = pd.DataFrame(
        [(asid, winter) for asid in range(1, 25) for winter in range(2001, 2007)],
        columns=["asid", "winter"],
    )
    rows = len(soum_winters)
    soum_winters["aimag"] = "aimag " + (soum_winters["asid"] % 3).astype(str)
    for feature in FEATURES:
        if feature != "zone":
            soum_winters[feature] = rng.uniform(0, 200, rows)
    soum_winters["zone"] = pd.Categorical(rng.choice(ZONES, rows), categories=ZONES)
    dry = soum_winters["summer_rain_pct_normal"] < 60
    dzud = rng.random(rows) < np.where(dry, 0.7, 0.05)
    soum_winters["dzud"] = pd.array(dzud, dtype="boolean")
    soum_winters["dzud_deaths"] = pd.array([None] * rows, dtype="boolean")

    forecasts = []
    for issue in ISSUES:
        forecast = soum_winters.assign(issue=issue)
        if issue == "nov":
            forecast[[*DECEMBER_ONLY_FEATURES, *JANUARY_ONLY_FEATURES]] = np.nan
        elif issue == "dec":
            forecast[JANUARY_ONLY_FEATURES] = np.nan
        forecasts.append(forecast)
    return pd.concat(forecasts, ignore_index=True)


def january() -> pd.DataFrame:
    forecasts = table()
    return forecasts[forecasts["issue"] == "jan"]


def test_no_held_out_winter_or_aimag_is_ever_trained_on():
    rows = january()

    for column in ("winter", "aimag"):
        risk = held_out_risk(rows, TrainingSpy(column), [column], column)

        assert (risk == 0).all(), column


def test_each_scheme_holds_out_its_own_column(monkeypatch):
    # monkeypatch swaps the four forecasts for one spy on asid, for this test
    # only. Holding out a winter, every soum was seen in the other winters:
    # risk 1. Holding out an aimag, its soums were never seen: risk 0.
    monkeypatch.setattr(
        backtest, "make_models", lambda features: {"spy": TrainingSpy("asid")}
    )

    predictions = run_backtest(table(), issues=["jan"])

    risk = predictions.groupby("scheme")["risk"].agg(["min", "max"])
    assert risk.loc["winter"].tolist() == [1, 1]
    assert risk.loc["aimag"].tolist() == [0, 0]


def test_the_model_passed_in_is_never_trained():
    model = SoumRate()

    held_out_risk(january(), model, [], "winter")

    # Each group trains a clone, so the caller's model stays untrained.
    assert not hasattr(model, "rates_")


def test_a_row_with_an_unknown_training_label_still_gets_a_risk():
    rows = january().copy()
    rows.loc[rows.index[:10], "dzud"] = pd.NA

    risk = held_out_risk(rows, SoumRate(), [], "winter")

    assert risk.notna().all()


def test_each_issue_gets_only_its_available_features():
    assert not (set(DECEMBER_ONLY_FEATURES) | set(JANUARY_ONLY_FEATURES)) & set(
        features_for("nov")
    )
    assert set(DECEMBER_ONLY_FEATURES) <= set(features_for("dec"))
    assert not set(JANUARY_ONLY_FEATURES) & set(features_for("dec"))
    assert (set(DECEMBER_ONLY_FEATURES) | set(JANUARY_ONLY_FEATURES)) <= set(
        features_for("jan")
    )


def test_walk_forward_trains_only_on_earlier_winters():
    rows = january()
    risk = walk_forward_risk(rows, TrainingSpy("winter"), ["winter"], first_winter=2002)

    # 2001 is before first_winter (NaN); 2002-2006 never saw their own winter.
    assert risk[rows["winter"] == 2001].isna().all()
    assert (risk[rows["winter"] >= 2002] == 0).all()


def test_run_backtest_predicts_every_row_once_per_scheme_issue_and_model():
    forecasts = table()
    rows_per_issue = len(forecasts) // len(ISSUES)

    predictions = run_backtest(forecasts, schemes=["winter", "aimag"])

    assert len(predictions) == 2 * len(ISSUES) * 4 * rows_per_issue
    keys = ["scheme", "issue", "model", "asid", "winter"]
    assert not predictions.duplicated(keys).any()
    assert predictions["risk"].between(0, 1).all()


def test_the_models_find_dzuds_after_dry_summers_in_unseen_winters():
    predictions = run_backtest(table(), schemes=["winter"])

    for model in ("logistic", "boosted_trees"):
        for issue in ISSUES:
            rows = predictions[
                (predictions["model"] == model) & (predictions["issue"] == issue)
            ]
            assert score(rows, "dzud")["auc"] > 0.7, (model, issue)
