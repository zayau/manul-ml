"""Features, checked on two made-up soums from 1975 to 2012."""

import numpy as np
import pandas as pd
import pytest

from manul_ml import features
from manul_ml.availability import ISSUES
from manul_ml.features import (
    FEATURES,
    FIRST_WINTER_END_YEAR,
    ID_COLUMNS,
    anom_from_normal,
    feature_table,
    leaked_features,
    one_forecast,
    pct_of_normal,
)

# Every soum_year column a feature reads. Each has a rule in available_from.
COLUMNS = [
    "census_dec_su",
    "survey_jun_su",
    "ndvi_landsat",
    "sr_summer_precip_mm",
    "sr_summer_temp_c",
    "wr_autumn_snowfall_mm",
    "wr_autumn_snow_cover_pct",
    "wr_dec_snow_cover_pct",
    "wr_dec_snowfall_mm",
    "wr_dec_days_below_minus30",
]
YEARS = range(1975, 2013)
SOUMS = pd.DataFrame(
    {"asid": [1, 2], "area_km2": [10.0, 20.0], "zone": ["Steppe zone", "Desert zone"]}
)


def soum_years() -> pd.DataFrame:
    """One row per made-up soum and year, with no values yet."""
    rows = [(asid, year) for asid in SOUMS["asid"] for year in YEARS]
    return pd.DataFrame(rows, columns=["asid", "year"])


def values_are_years() -> pd.DataFrame:
    """Every value is its own row's year, so a feature shows which year it read."""
    table = soum_years()
    for column in COLUMNS:
        table[column] = table["year"].astype(float)
    return table


def random_values(seed: int = 0) -> pd.DataFrame:
    """Random values between 50 and 100.

    Between 50 and 100 no herd falls by more than half or more than doubles,
    so no change is thrown out as impossible and every loss is known. A leak
    then can't hide behind a NaN that is NaN in both tables.
    """
    rng = np.random.default_rng(seed)
    table = soum_years()
    for column in COLUMNS:
        table[column] = rng.uniform(50, 100, len(table))
    return table


def test_each_feature_reads_the_year_it_should():
    table = feature_table(values_are_years(), SOUMS)
    nov = one_forecast(table, 2000, "nov").iloc[0]  # soum 1, area 10 km2
    dec = one_forecast(table, 2000, "dec").iloc[0]
    jan = one_forecast(table, 2000, "jan").iloc[0]

    for forecast in (nov, dec, jan):
        # Summer 1999 ended in August 1999, before all three issue dates.
        assert forecast["summer_temp_c"] == 1999
        # 1999 against the mean of 1989-1998, which is 1993.5.
        assert forecast["summer_rain_pct_normal"] == pytest.approx(1999 / 1993.5 * 100)
        assert forecast["ndvi_pct_normal"] == pytest.approx(1999 / 1993.5 * 100)
        # December 1998 is the newest census out by 1 November 1999.
        assert forecast["herd_su_per_km2"] == 1998 / 10
        assert forecast["herd_pct_10yr_mean"] == pytest.approx(1998 / 1992.5 * 100)
        assert forecast["zone"] == "Steppe zone"

    # Row 2000 holds autumn 1999 (available Dec & Jan) and Dec 1999 (Jan only).
    # 2000 minus the mean of 1990-1999 (1994.5) is +5.5.
    assert np.isnan(nov["autumn_snow_cover_anom"])
    assert dec["autumn_snow_cover_anom"] == pytest.approx(2000 - 1994.5)
    assert jan["autumn_snow_cover_anom"] == pytest.approx(2000 - 1994.5)
    assert np.isnan(nov["dec_snow_cover_anom"])
    assert np.isnan(dec["dec_snow_cover_anom"])
    assert jan["dec_snow_cover_anom"] == pytest.approx(2000 - 1994.5)


def test_the_winter_after_the_last_year_reads_only_earlier_years():
    # The made-up years end in 2012, so winter 2013 has no row of its own.
    table = feature_table(values_are_years(), SOUMS)
    nov = one_forecast(table, 2013, "nov").iloc[0]  # soum 1, area 10 km2
    dec = one_forecast(table, 2013, "dec").iloc[0]
    jan = one_forecast(table, 2013, "jan").iloc[0]

    assert nov["summer_temp_c"] == 2012
    # 2012 against the mean of 2002-2011, which is 2006.5.
    assert nov["ndvi_pct_normal"] == pytest.approx(2012 / 2006.5 * 100)
    assert nov["herd_su_per_km2"] == 2011 / 10
    # Autumn and December 2012 would be in row 2013, which is empty.
    assert np.isnan(dec["autumn_snow_cover_anom"])
    assert np.isnan(jan["dec_snow_cover_anom"])


def test_one_row_per_soum_winter_and_issue():
    table = feature_table(random_values(), SOUMS)
    last_winter = YEARS[-1] + 1  # 2013: the made-up years end in 2012
    winters = last_winter - FIRST_WINTER_END_YEAR + 1  # 1982 to 2013: 32

    assert len(table) == len(SOUMS) * winters * len(ISSUES)
    assert not table.duplicated(["asid", "winter", "issue"]).any()
    assert list(table.columns) == [*ID_COLUMNS, *FEATURES]
    # A pandas date column, not Python date objects (dtype object).
    assert table["issue_date"].dtype == "datetime64[ms]"


def test_pct_of_normal_leaves_each_year_out_of_its_own_normal():
    values = pd.DataFrame([[100, 100, 100, 100, 100, 200.0]], columns=range(2000, 2006))

    pct = pct_of_normal(values)

    # 200 against the five years before it (100) is 200%. A normal that
    # included the 200 itself would be 116.7 and give 171%.
    assert pct.loc[0, 2005] == pytest.approx(200)
    # Before 2005 there are fewer than 5 earlier years, so no normal.
    assert pct.loc[0, 2000:2004].isna().all()


def test_anom_from_normal_leaves_each_year_out_of_its_own_normal():
    values = pd.DataFrame([[10, 10, 10, 10, 10, 25.0]], columns=range(2000, 2006))

    anom = anom_from_normal(values)

    # 25 minus the mean of the five years before it (10) is +15.
    assert anom.loc[0, 2005] == pytest.approx(15)
    assert anom.loc[0, 2000:2004].isna().all()


def test_no_forecast_reads_numbers_published_after_its_issue_date():
    soum_year = random_values()
    # To the winter after the last year: it is the one that really goes out.
    winters = range(FIRST_WINTER_END_YEAR, YEARS[-1] + 2)

    leaks = {
        (winter, issue): leaked_features(soum_year, SOUMS, winter, issue)
        for winter in winters
        for issue in ISSUES
    }

    assert len(leaks) == 96  # 32 winters x 3 issues
    # Only the forecasts that leaked, so a failure shows which read what.
    assert {forecast: leaked for forecast, leaked in leaks.items() if leaked} == {}


def with_census_before_the_winter(soum_year, soums) -> pd.DataFrame:
    """A leaky builder: the features plus the December census just before each winter.

    The December t-1 census is published in mid-January t, after both issue dates.
    """
    table = feature_table(soum_year, soums)
    census = soum_year.set_index(["asid", "year"])["census_dec_su"]
    december_before = pd.MultiIndex.from_arrays([table["asid"], table["winter"] - 1])
    table["census_december_before"] = census.reindex(december_before).to_numpy()
    return table


@pytest.mark.parametrize("issue", ISSUES)
def test_a_leaky_builder_is_caught(issue):
    leaked = leaked_features(
        random_values(), SOUMS, 2000, issue, build_table=with_census_before_the_winter
    )

    assert leaked == ["census_december_before"]


def test_unblanked_features_leak_into_earlier_issues(monkeypatch):
    soum_year = random_values()
    # Forget to blank autumn in November.
    monkeypatch.setattr(features, "DECEMBER_ONLY_FEATURES", [])
    assert leaked_features(soum_year, SOUMS, 2000, "nov") == ["autumn_snow_cover_anom"]
    assert leaked_features(soum_year, SOUMS, 2000, "dec") == []
    # Forget to blank December weather in December.
    monkeypatch.setattr(features, "JANUARY_ONLY_FEATURES", [])
    assert leaked_features(soum_year, SOUMS, 2000, "dec") == [
        "dec_snow_cover_anom",
        "dec_snowfall_anom",
        "dec_days_below_minus30_anom",
    ]
    assert leaked_features(soum_year, SOUMS, 2000, "jan") == []
