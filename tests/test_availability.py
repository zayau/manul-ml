"""When forecasts go out and when each number becomes available to them."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from manul_ml.availability import available_from, issue_date, randomize_unavailable

# The first forecast for winter 2010, the 2009-10 winter.
NOVEMBER_2009 = date(2009, 11, 1)


def test_the_three_forecasts_go_out_on_1_november_1_december_and_1_january():
    assert issue_date(2010, "nov") == date(2009, 11, 1)
    assert issue_date(2010, "dec") == date(2009, 12, 1)
    assert issue_date(2010, "jan") == date(2010, 1, 1)


@pytest.mark.parametrize(
    "column, row_year, first_usable_day",
    [
        # The case that matters most: the December 2009 census is published
        # in mid-January 2010, after both forecasts for winter 2010.
        ("census_dec_su", 2009, date(2010, 2, 1)),
        # Deaths, young animals and households come out with the census.
        ("deaths_su", 2009, date(2010, 2, 1)),
        ("young_sheep", 2009, date(2010, 2, 1)),
        ("herder_households", 2009, date(2010, 2, 1)),
        ("survey_jun_su", 2009, date(2009, 8, 1)),
        ("ndvi_landsat", 2009, date(2009, 9, 1)),
        # Row 2010's autumn is September to November 2009.
        ("wr_autumn_snowfall_mm", 2010, date(2009, 12, 1)),
        # Row 2010's dec is December 2009, available 1 January 2010.
        ("wr_dec_snow_cover_pct", 2010, date(2010, 1, 1)),
        ("wr_winter_temp_c", 2010, date(2010, 3, 1)),
        ("sr_spring_precip_mm", 2010, date(2010, 6, 1)),
        ("sr_summer_temp_c", 2009, date(2009, 9, 1)),
    ],
)
def test_available_from(column, row_year, first_usable_day):
    assert available_from(column, row_year) == first_usable_day


def test_an_unknown_issue_is_refused():
    with pytest.raises(ValueError, match="'feb'"):
        issue_date(2010, "feb")


def test_a_column_without_a_rule_is_refused():
    with pytest.raises(ValueError, match="hay_price"):
        available_from("hay_price", 2009)


def three_years() -> pd.DataFrame:
    """One soum over 2008-2010: a December census and a float32 summer column."""
    return pd.DataFrame(
        {
            "asid": 1,
            "year": [2008, 2009, 2010],
            "census_dec_su": [100.0, 200.0, np.nan],
            "sr_summer_temp_c": np.array([15.0, 16.0, 17.0], dtype="float32"),
        }
    )


def test_only_unpublished_years_are_randomized():
    after = randomize_unavailable(three_years(), NOVEMBER_2009).set_index("year")

    # December 2008 was published in January 2009: kept exactly.
    assert after.loc[2008, "census_dec_su"] == 100.0
    # December 2009 is published in January 2010: replaced.
    assert after.loc[2009, "census_dec_su"] != 200.0


def test_an_unpublished_nan_becomes_a_number():
    # A NaN would slip through a mean unnoticed; a number can't.
    after = randomize_unavailable(three_years(), NOVEMBER_2009).set_index("year")

    assert pd.notna(after.loc[2010, "census_dec_su"])


def test_a_float32_column_stays_float32():
    after = randomize_unavailable(three_years(), NOVEMBER_2009).set_index("year")

    assert after["sr_summer_temp_c"].dtype == "float32"
    # Summer 2009 ended in August: kept exactly. Summer 2010: replaced.
    assert after.loc[2009, "sr_summer_temp_c"] == np.float32(16.0)
    assert after.loc[2010, "sr_summer_temp_c"] != np.float32(17.0)


def test_the_real_table_is_left_alone():
    table = three_years()

    randomize_unavailable(table, NOVEMBER_2009)

    pd.testing.assert_frame_equal(table, three_years())
