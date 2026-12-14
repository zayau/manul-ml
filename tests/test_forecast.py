"""The shipped model: which rows it learns from, and what it learns."""

import json

import numpy as np
import pandas as pd
import pytest
from test_backtest import table

from manul_ml.backtest import features_for
from manul_ml.forecast import (
    MissingInputsError,
    ModelVersionError,
    calibrate_to_outlook,
    contributions,
    load_model,
    metadata,
    predict,
    readable,
    risk_rows,
    save_model,
    top_reasons,
    train,
    train_final,
    training_rows,
    weights,
)


def test_training_rows_keep_one_issue_with_a_known_label():
    forecasts = table()
    first_november = forecasts.index[forecasts["issue"] == "nov"][0]
    forecasts.loc[first_november, "dzud"] = None

    rows = training_rows(forecasts, "nov")

    assert (rows["issue"] == "nov").all()
    assert rows["dzud"].notna().all()
    assert len(rows) == 24 * 6 - 1


def test_last_winter_keeps_only_winters_up_to_it():
    rows = training_rows(table(), "jan", last_winter=2004)

    assert sorted(rows["winter"].unique()) == [2001, 2002, 2003, 2004]


def test_january_model_learns_that_dry_summers_bring_dzuds():
    rows = training_rows(table(), "jan")

    model = train_final(rows, "jan")
    risk = model.predict_proba(rows[["asid", *features_for("jan")]])[:, 1]

    dry = (rows["summer_rain_pct_normal"] < 60).to_numpy()
    assert risk[dry].mean() > 3 * risk[~dry].mean()
    # With an intercept, the mean risk lands near the dzud share it learned
    # from. A big gap means the wrong rows or labels.
    assert abs(risk.mean() - rows["dzud"].astype(float).mean()) < 0.01


def test_november_model_has_no_autumn_feature():
    model = train_final(training_rows(table(), "nov"), "nov")

    names = model[:-1].get_feature_names_out()

    assert not any("autumn" in name for name in names)


def trained(issue: str):
    """The made-up table's rows for ``issue``, and a model trained on them."""
    rows = training_rows(table(), issue)
    return rows, train_final(rows, issue)


def test_a_saved_model_loads_back_unchanged(tmp_path):
    rows, model = trained("jan")
    save_model(model, metadata(rows, "jan"), tmp_path)

    loaded = load_model("jan", tmp_path)

    X = rows[["asid", *features_for("jan")]]
    assert (loaded.predict_proba(X) == model.predict_proba(X)).all()


def test_metadata_says_what_the_model_learned_from(tmp_path):
    rows, model = trained("nov")
    _, meta_path = save_model(model, metadata(rows, "nov"), tmp_path)

    meta = json.loads(meta_path.read_text())

    assert meta["issue"] == "nov"
    assert (meta["first_winter"], meta["last_winter"]) == (2001, 2006)
    assert meta["rows"] == len(rows)
    assert meta["features"] == features_for("nov")


def test_a_model_from_another_sklearn_is_refused_before_unpickling(tmp_path):
    rows, model = trained("jan")
    old_meta = metadata(rows, "jan") | {"sklearn": "0.1.0"}
    model_path, _ = save_model(model, old_meta, tmp_path)
    # Junk instead of a pickle: if load_model unpickled before checking the
    # version, it would fail with another error.
    model_path.write_bytes(b"not a pickle")

    with pytest.raises(
        ModelVersionError, match="uv run python -m manul_ml.forecast train"
    ):
        load_model("jan", tmp_path)


def test_a_missing_model_names_the_command_that_makes_it(tmp_path):
    with pytest.raises(
        FileNotFoundError, match="uv run python -m manul_ml.forecast train"
    ):
        load_model("jan", tmp_path)


def test_readable_names():
    assert readable("numbers__summer_rain_pct_normal") == "summer_rain_pct_normal"
    assert readable("log__herd_su_per_km2") == "log herd_su_per_km2"
    assert readable("zone__zone_Desert zone") == "zone: Desert zone"
    assert readable("numbers__missingindicator_ndvi_pct_normal") == (
        "ndvi_pct_normal missing"
    )


def test_weights_are_sorted_by_size_with_their_odds():
    _, model = trained("jan")

    table = weights(model)

    assert len(table) == model[-1].coef_.shape[1]
    assert table["weight"].abs().is_monotonic_decreasing
    assert table["odds_multiplier"].to_numpy() == pytest.approx(np.exp(table["weight"]))
    # Dry summers make the dzuds in the made-up table, so rain comes first
    # and lowers the risk.
    assert table.loc[0, "input"] == "summer_rain_pct_normal"
    assert table.loc[0, "weight"] < 0


def test_train_saves_all_models_and_the_weights_page(tmp_path):
    models_dir = tmp_path / "models"

    written = train(table(), models_dir, tmp_path / "forecast_weights.md")

    assert len(written) == 7  # 3 issues x (joblib + json) + report
    assert all(path.exists() for path in written)
    page = written[-1].read_text(encoding="utf-8")
    assert "## Issued nov" in page
    assert "## Issued dec" in page
    assert "## Issued jan" in page
    load_model("nov", models_dir)
    load_model("dec", models_dir)


def made_up_features():
    """The made-up table with the issue_date column the real feature table has."""
    return table().assign(issue_date=pd.Timestamp("2005-01-01"))


def test_risk_rows_rank_every_soum_and_flag_the_top_fifth():
    _, model = trained("jan")

    ranked = risk_rows(model, made_up_features(), 2005, "jan")

    assert len(ranked) == 24
    assert ranked["asid"].is_unique
    assert ranked["rank"].tolist() == list(range(1, 25))
    assert ranked["risk"].is_monotonic_decreasing
    # 0.2 x 24 = 4.8, rounded up to 5 soums.
    assert ranked["top_fifth"].tolist() == [True] * 5 + [False] * 19


def test_risk_rows_refuse_an_input_missing_almost_everywhere():
    _, model = trained("jan")
    features = made_up_features()
    features.loc[features["issue"] == "jan", "autumn_snow_cover_anom"] = np.nan

    with pytest.raises(MissingInputsError, match="autumn_snow_cover_anom"):
        risk_rows(model, features, 2005, "jan")


def test_risk_rows_refuse_a_winter_with_no_features():
    _, model = trained("jan")

    with pytest.raises(MissingInputsError, match="2030"):
        risk_rows(model, made_up_features(), 2030, "jan")


def test_predict_writes_one_risk_file(tmp_path):
    models_dir = tmp_path / "models"
    train(table(), models_dir, tmp_path / "forecast_weights.md")
    made_up_features().to_parquet(tmp_path / "features.parquet", index=False)

    risk_path = predict(2005, "nov", models_dir, tmp_path)

    assert risk_path.name == "risk_by_soum_2005_nov.parquet"
    assert len(pd.read_parquet(risk_path)) == 24


def test_contributions_add_up_to_the_log_odds():
    rows, model = trained("jan")
    X = rows[["asid", *features_for("jan")]]

    added = contributions(model, X)

    risk = model.predict_proba(X)[:, 1]
    log_odds = np.log(risk / (1 - risk))
    total = added.sum(axis=1) + model[-1].intercept_[0]
    assert total.to_numpy() == pytest.approx(log_odds)
    names = model[:-1].get_feature_names_out()
    assert list(added.columns) == [readable(name) for name in names]


def test_top_reasons_name_the_biggest_raises_without_missing_flags_or_zones():
    added = pd.DataFrame(
        [
            [0.5, 0.9, 2.0, 1.5, 0.1, 0.05],
            [-0.5, 0.0, -1.0, 0.8, -0.2, -0.1],
        ],
        columns=["a", "b", "c missing", "zone: Desert zone", "d", "e"],
    )

    assert top_reasons(added).tolist() == ["b, a, d", ""]


def test_flagged_soums_are_flagged_first_for_dry_summers():
    _, model = trained("jan")

    ranked = risk_rows(model, made_up_features(), 2005, "jan")

    flagged = ranked[ranked["top_fifth"]]
    first_reasons = flagged["top_reasons"].str.split(", ").str[0]
    assert (first_reasons == "summer_rain_pct_normal").all()


def test_calibrate_to_outlook_hits_target_mean_and_preserves_order():
    raw = pd.Series([0.05, 0.12, 0.25, 0.40], index=[10, 20, 30, 40])

    calibrated = calibrate_to_outlook(raw, target_mean=0.50)

    assert calibrated.mean() == pytest.approx(0.50, abs=1e-4)
    assert calibrated.between(0, 1).all()
    assert calibrated.is_monotonic_increasing
    assert list(calibrated.index) == [10, 20, 30, 40]


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.2])
def test_calibrate_to_outlook_rejects_out_of_range_target(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibrate_to_outlook(pd.Series([0.1, 0.2]), bad)


def test_risk_rows_with_outlook_shifts_mean_without_changing_rank():
    _, model = trained("jan")
    raw = risk_rows(model, made_up_features(), 2005, "jan")
    shifted = risk_rows(model, made_up_features(), 2005, "jan", outlook=0.40)

    assert shifted["risk"].mean() == pytest.approx(0.40, abs=1e-4)
    assert shifted["asid"].tolist() == raw["asid"].tolist()
