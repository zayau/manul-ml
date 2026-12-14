"""The scores, checked on hand-made predictions with known answers."""

import numpy as np
import pandas as pd
import pytest

from manul_ml.scores import calibration, caught_in_top, score, scores_by_winter


def table(**columns) -> pd.DataFrame:
    """A predictions table. dzud gets the "boolean" type, so None becomes <NA>."""
    return pd.DataFrame(columns).astype({"dzud": "boolean"})


def test_a_perfect_ranking_gets_auc_1_and_catches_every_dzud():
    # Two winters of 10 soums. In each, the 2 dzuds have the 2 highest risks.
    perfect = table(
        winter=[2010] * 10 + [2011] * 10,
        risk=[0.9, 0.8, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.05, 0.0] * 2,
        dzud=([True] * 2 + [False] * 8) * 2,
    )

    scores = score(perfect, "dzud")

    assert scores["auc"] == 1.0
    assert scores["caught_top20"] == 1.0


def test_the_top_is_counted_within_each_winter():
    # 2011's dzud has risk 0.4, below every soum of 2010, but it is the
    # riskiest soum of its own winter, so it is caught.
    two_winters = table(
        winter=[2010] * 5 + [2011] * 5,
        risk=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05],
        dzud=[True, False, False, False, False, True, False, False, False, False],
    )

    assert caught_in_top(two_winters, "dzud") == 1.0


def test_the_top_is_a_fifth_of_the_soums_rounded_up():
    # 7 soums: 20% is 1.4, so the top holds 2. The dzuds are 2nd and 3rd.
    seven = table(
        winter=2010,
        risk=[0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        dzud=[False, True, True, False, False, False, False],
    )

    assert caught_in_top(seven, "dzud") == 0.5


def test_equal_risks_catch_about_20_percent_like_a_lottery():
    # 10 winters x 1,000 soums, all with the same risk. Each winter's 250
    # dzuds come first in the table, so ties settled by row order would
    # catch 80% of them. A lottery catches about 20%.
    dzud = ([True] * 250 + [False] * 750) * 10
    lottery = table(winter=np.repeat(np.arange(2000, 2010), 1000), risk=0.5, dzud=dzud)

    assert caught_in_top(lottery, "dzud") == pytest.approx(0.2, abs=0.03)


def test_the_brier_score_is_the_mean_squared_gap_to_what_happened():
    # A dzud counts as 1 and a calm winter as 0.
    four = table(
        winter=2010, risk=[0.9, 0.4, 0.0, 0.2], dzud=[True, False, False, True]
    )

    expected = (0.1**2 + 0.4**2 + 0.0**2 + 0.8**2) / 4
    assert score(four, "dzud")["brier"] == pytest.approx(expected)


def test_rows_without_a_label_are_left_out():
    # The unlabelled soum has the highest risk. If it were kept, it would
    # take the only place in the top 20% and the dzud would be missed.
    with_unknown = table(
        winter=2010,
        risk=[0.99, 0.9, 0.5, 0.3, 0.1],
        dzud=[None, True, False, False, False],
    )

    scores = score(with_unknown, "dzud")

    assert scores["rows"] == 4
    assert scores["dzud_share"] == 0.25
    assert scores["caught_top20"] == 1.0


# Any warning fails this test, so it also checks that sklearn's warning for a
# winter without both kinds of outcome is avoided.
@pytest.mark.filterwarnings("error")
def test_a_winter_with_no_dzud_has_nan_auc_and_nan_catch():
    two_winters = table(
        winter=[2010] * 5 + [2011] * 5,
        risk=[0.9, 0.6, 0.4, 0.1, 0.05] * 2,
        dzud=[True, False, False, False, False] + [False] * 5,
    )

    by_winter = scores_by_winter(two_winters, "dzud").set_index("winter")

    assert by_winter.loc[2010, "auc"] == 1.0
    assert pd.isna(by_winter.loc[2011, "auc"])
    assert pd.isna(by_winter.loc[2011, "caught_top20"])


def test_calibration_keeps_empty_bins_and_puts_a_risk_of_0_in_the_first():
    risks = table(
        winter=2010, risk=[0.0, 0.03, 0.5, 0.9], dzud=[False, False, True, True]
    )

    bins = calibration(risks, "dzud")

    assert bins["rows"].tolist() == [2, 0, 0, 0, 2]
