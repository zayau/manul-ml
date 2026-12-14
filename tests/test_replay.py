"""The replay: a past winter forecast by a model that only knew the winters before."""

import numpy as np
import pandas as pd
from test_backtest import table

from manul_ml import replay as replay_module
from manul_ml.availability import ISSUES
from manul_ml.forecast import train_final
from manul_ml.replay import by_aimag, replay, replay_scores, replay_text


def made_up_inputs():
    """The made-up table, its feature table, labels and soums, for a replay."""
    forecasts = table()
    feature_table = forecasts.assign(issue_date=pd.Timestamp("2005-01-01"))
    january = forecasts[forecasts["issue"] == "jan"]
    labels = january[["asid", "winter", "dzud", "dzud_deaths"]].assign(
        loss=np.nan, deaths_share=np.linspace(0, 0.5, 24 * 6)
    )
    soums = (
        january[["asid", "aimag"]]
        .drop_duplicates()
        .rename(columns={"aimag": "aimag_en"})
    )
    return forecasts, feature_table, labels, soums


def test_replay_trains_only_on_the_winters_before(monkeypatch):
    last_winters = []

    def spy(rows, issue):
        last_winters.append(rows["winter"].max())
        return train_final(rows, issue)

    monkeypatch.setattr(replay_module, "train_final", spy)
    forecasts, feature_table, labels, _ = made_up_inputs()

    replay(forecasts, feature_table, labels, 2005, "jan")

    assert last_winters == [2004]


def test_replay_sets_each_soums_label_beside_its_risk():
    forecasts, feature_table, labels, _ = made_up_inputs()

    replayed = replay(forecasts, feature_table, labels, 2005, "jan")

    assert len(replayed) == 24
    expected = labels[labels["winter"] == 2005].set_index("asid")["dzud"]
    assert replayed.set_index("asid")["dzud"].sort_index().equals(expected)


def test_a_soum_without_a_label_keeps_its_risk():
    forecasts, feature_table, labels, _ = made_up_inputs()
    soum_1_in_2005 = (labels["asid"] == 1) & (labels["winter"] == 2005)

    replayed = replay(forecasts, feature_table, labels[~soum_1_in_2005], 2005, "jan")

    assert len(replayed) == 24
    assert pd.isna(replayed.set_index("asid").loc[1, "dzud"])


def test_scores_leave_out_a_label_with_no_known_value():
    forecasts, feature_table, labels, _ = made_up_inputs()

    scores = replay_scores(replay(forecasts, feature_table, labels, 2005, "jan"))

    # The made-up deaths label is unknown everywhere.
    assert scores["label"].tolist() == ["dzud"]


def test_by_aimag_counts_every_soum_worst_deaths_first():
    forecasts, feature_table, labels, soums = made_up_inputs()

    aimags = by_aimag(replay(forecasts, feature_table, labels, 2005, "jan"), soums)

    assert aimags["soums"].sum() == 24
    assert aimags["mean_deaths"].is_monotonic_decreasing


def test_the_page_names_the_winter_and_both_issues():
    forecasts, feature_table, labels, soums = made_up_inputs()
    replays = {
        issue: replay(forecasts, feature_table, labels, 2005, issue) for issue in ISSUES
    }

    page = replay_text(replays, soums, 2005)

    assert "# Replay of winter 2004-05" in page
    assert "up to 2004" in page
    assert "## Issued nov" in page
    assert "## Issued jan" in page


def test_by_aimag_falls_back_to_the_dzud_share_without_deaths():
    forecasts, feature_table, labels, soums = made_up_inputs()
    no_deaths = labels.assign(deaths_share=np.nan)

    aimags = by_aimag(replay(forecasts, feature_table, no_deaths, 2005, "jan"), soums)

    assert aimags["dzud_share"].is_monotonic_decreasing
