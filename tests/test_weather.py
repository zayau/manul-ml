"""The weather download's date rules and unit changes, and how build adds it.

None of these needs Earth Engine.
"""

from datetime import date

import pandas as pd
import pytest

from manul_ml.data.weather import (
    COLUMNS,
    add_weather,
    complete,
    read_weather,
    season_dates,
    to_rows,
)


def test_season_dates_follow_the_release():
    assert season_dates(2027, "autumn") == (date(2026, 9, 1), date(2026, 12, 1))
    assert season_dates(2027, "dec") == (date(2026, 12, 1), date(2027, 1, 1))
    assert season_dates(2026, "summer") == (date(2026, 6, 1), date(2026, 9, 1))


def test_an_unknown_season_raises():
    with pytest.raises(ValueError, match="spring"):
        season_dates(2026, "spring")


def test_a_season_is_complete_once_its_last_day_is_in():
    assert complete("wr_autumn_snowfall_mm", 2027, date(2026, 11, 30))
    assert not complete("wr_autumn_snowfall_mm", 2027, date(2026, 11, 29))
    assert complete("wr_dec_snow_cover_pct", 2027, date(2026, 12, 31))
    assert not complete("wr_dec_snow_cover_pct", 2027, date(2026, 12, 30))


def test_to_rows_converts_to_the_releases_units():
    properties = [
        {
            "asid": 1101,
            "sr_summer_precip_mm": 0.18,
            "sr_summer_temp_c": 290.15,
            "wr_autumn_snowfall_mm": 0.02,
            "wr_autumn_snow_cover_pct": 17.5,
        }
    ]

    row = to_rows(properties, 2026, date(2026, 11, 30)).iloc[0]

    assert row["sr_summer_precip_mm"] == pytest.approx(180)
    assert row["sr_summer_temp_c"] == pytest.approx(17)
    assert row["wr_autumn_snowfall_mm"] == pytest.approx(20)
    assert row["wr_autumn_snow_cover_pct"] == 17.5


def test_to_rows_leaves_missing_and_unfinished_values_empty():
    properties = [
        {
            "asid": 1101,
            "sr_summer_precip_mm": None,
            "sr_summer_temp_c": 290.15,
            "wr_autumn_snowfall_mm": 0.02,
            "wr_autumn_snow_cover_pct": 17.5,
        }
    ]

    missing = to_rows(properties, 2026, date(2026, 11, 30)).iloc[0]
    unfinished = to_rows(properties, 2027, date(2026, 11, 20)).iloc[0]

    assert pd.isna(missing["sr_summer_precip_mm"])
    assert pd.isna(unfinished["wr_autumn_snowfall_mm"])


def test_read_weather_without_files_says_what_to_run(tmp_path):
    with pytest.raises(
        FileNotFoundError, match="uv run python -m manul_ml.data weather"
    ):
        read_weather(tmp_path)


def test_read_weather_reads_every_file(tmp_path):
    properties = [{"asid": 1101, **{column: 0.01 for column in COLUMNS}}]
    for row_year in (2025, 2026):
        rows = to_rows(properties, row_year, date(2026, 11, 30))
        rows.to_parquet(tmp_path / f"{row_year}.parquet", index=False)

    weather = read_weather(tmp_path)

    assert weather["year"].tolist() == [2025, 2026]


def made_up_soum_year() -> pd.DataFrame:
    """Two soums in 2025, with the release's weather at 100.0 and a census.

    The weather columns come before the census, as in the real soum_year, so
    a merge that moved them to the end would show.
    """
    return pd.DataFrame(
        {
            "asid": [1101, 1102],
            "year": [2025, 2025],
            **{column: [100.0, 100.0] for column in COLUMNS},
            "census_dec_total": [5000.0, 8000.0],
        }
    )


def made_up_weather(asids: list[int], years: list[int]) -> pd.DataFrame:
    """Our weather for each (asid, year) pair, every column 7.0."""
    return pd.DataFrame(
        {"asid": asids, "year": years, **{column: 7.0 for column in COLUMNS}}
    )


def test_add_weather_replaces_existing_and_appends_new_columns():
    soum_year = made_up_soum_year().drop(columns=["wr_dec_snow_cover_pct"])

    combined = add_weather(soum_year, made_up_weather([1101, 1102], [2025, 2025]))

    assert (combined[list(COLUMNS)] == 7.0).all().all()
    assert combined["census_dec_total"].tolist() == [5000.0, 8000.0]
    assert combined.columns.tolist() == [*soum_year.columns, "wr_dec_snow_cover_pct"]


def test_a_year_only_in_the_weather_becomes_a_new_row():
    combined = add_weather(made_up_soum_year(), made_up_weather([1101], [2026]))

    new = combined[combined["year"] == 2026]
    assert new["asid"].tolist() == [1101]
    assert new["census_dec_total"].isna().all()
    assert (new[list(COLUMNS)] == 7.0).all().all()


def test_weather_for_an_unknown_soum_raises():
    with pytest.raises(ValueError, match="9999"):
        add_weather(made_up_soum_year(), made_up_weather([9999], [2025]))
