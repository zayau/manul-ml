"""Winter losses and dzud labels, checked on tiny hand-made tables."""

import numpy as np
import pandas as pd
import pytest

from manul_ml.labels import december_from_june, label, winter_deaths, winter_losses


def soum_year(
    dec: dict[int, float], jun: dict[int, float] | None = None
) -> pd.DataFrame:
    """One soum (asid 1) with December census and June survey herds by year.

    A year missing from ``dec`` or ``jun`` gets NaN for that count.
    """
    jun = jun or {}
    years = sorted(set(dec) | set(jun))
    return pd.DataFrame(
        {
            "asid": 1,
            "year": years,
            "census_dec_su": [dec.get(y, np.nan) for y in years],
            "survey_jun_su": [jun.get(y, np.nan) for y in years],
        }
    )


def test_loss_runs_from_december_to_december():
    losses = winter_losses(soum_year({2000: 100, 2001: 80, 2002: 88}))

    # 2000 has no December before it, so it has no row.
    assert losses["winter"].tolist() == [2001, 2002]
    assert losses["herd_start_su"].tolist() == [100, 80]
    assert losses["herd_end_su"].tolist() == [80, 88]
    assert losses["loss"].tolist() == pytest.approx([0.2, -0.1])


def test_a_loss_of_exactly_ten_percent_is_a_dzud():
    # 1 - 90/100 is 0.09999999999999998 and would miss the threshold.
    losses = winter_losses(soum_year({2000: 100, 2001: 90}))

    assert losses["dzud"].tolist() == [True]


def test_label_turns_nan_into_na():
    dzud = label(pd.Series([0.05, 0.10, np.nan]))

    assert dzud.dtype == "boolean"
    assert dzud.tolist() == [False, True, pd.NA]


def test_a_zero_count_makes_both_winters_around_it_unknown():
    losses = winter_losses(soum_year({2000: 100, 2001: 0, 2002: 90, 2003: 80}))

    # 2001 ends at the 0 and 2002 starts at it; 2003 is untouched.
    assert losses["loss"].isna().tolist() == [True, True, False]
    assert losses["dzud"].isna().tolist() == [True, True, False]


@pytest.mark.parametrize("end", [10, 250], ids=["90% loss", "150% gain"])
def test_implausible_changes_are_unknown(end):
    losses = winter_losses(soum_year({2000: 100, 2001: end}))

    assert losses["loss"].isna().all()
    assert losses["dzud"].isna().all()


def test_december_from_june_uses_the_median_and_leaves_its_own_year_out():
    # December/June ratios: 0.8, 0.9, 0.5 in 2016-2018, and 0.95 in 2019.
    # Median of the other years is 0.8; their mean would be 0.733, and with
    # 2019 itself included the median would be 0.85.
    june = {2016: 100, 2017: 100, 2018: 100, 2019: 200}
    december = {2016: 80, 2017: 90, 2018: 50, 2019: 190}

    estimate = december_from_june(soum_year(december, june), 2019)

    assert estimate.loc[1] == pytest.approx(200 * 0.8)


def test_a_year_without_a_census_uses_the_june_estimate():
    june = {2016: 125, 2017: 125, 2018: 100}
    december = {2016: 100, 2017: 100}  # no December 2018 census

    losses = winter_losses(soum_year(december, june)).set_index("winter")

    assert losses.loc[2017, "end_source"] == "census"
    assert losses.loc[2018, "end_source"] == "june_survey"
    assert losses.loc[2018, "herd_end_su"] == pytest.approx(100 * 0.8)
    assert losses.loc[2018, "loss"] == pytest.approx(0.2)


def deaths_table(deaths: list[float]) -> pd.DataFrame:
    """Soums 1 and 2: 100 and 90 sheep units in December 2000, then ``deaths`` in 2001."""
    return pd.DataFrame(
        {
            "asid": [1, 1, 2, 2],
            "year": [2000, 2001, 2000, 2001],
            "census_dec_su": [100.0, 95.0, 90.0, 85.0],
            "deaths_su": [np.nan, deaths[0], np.nan, deaths[1]],
        }
    )


def test_deaths_of_exactly_six_percent_are_a_dzud():
    # 6 of 100 and 5.4 of 90 are both 6% of the herd at the December before.
    deaths = winter_deaths(deaths_table([6.0, 5.4]))

    assert deaths["winter"].tolist() == [2001, 2001]
    assert deaths["deaths_share"].tolist() == pytest.approx([0.06, 0.06])
    assert deaths["dzud_deaths"].tolist() == [True, True]


def test_unknown_deaths_give_na():
    deaths = winter_deaths(deaths_table([np.nan, 5.4]))

    assert deaths["dzud_deaths"].dtype == "boolean"
    assert deaths["dzud_deaths"].tolist() == [pd.NA, True]
