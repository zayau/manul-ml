"""The greenness download's year rules and rows, and how build adds them.

None of these needs Earth Engine.
"""

from datetime import date

import pandas as pd
import pytest

from manul_ml.data.greenness import (
    COLUMN,
    add_greenness,
    read_greenness,
    sensors_for,
    summer_over,
    to_rows,
)


def landsat_numbers(collections: list[str]) -> list[int]:
    """[5, 7] from the Landsat 5 and 7 collection names."""
    return [int(collection.split("/")[1][-1]) for collection in collections]


@pytest.mark.parametrize(
    "row_year, landsats",
    [(1990, [5]), (2010, [5, 7]), (2012, [7]), (2020, [7, 8]), (2024, [8, 9])],
)
def test_sensors_for_picks_the_landsats_that_flew(row_year, landsats):
    assert landsat_numbers(sensors_for(row_year)) == landsats


def test_a_summer_is_over_from_1_october():
    assert summer_over(2026, date(2026, 10, 1))
    assert not summer_over(2026, date(2026, 9, 30))


def test_to_rows_sorts_by_soum_and_leaves_missing_values_empty():
    properties = [{"asid": 8555, "mean": 0.31}, {"asid": 1101, "mean": None}]

    rows = to_rows(properties, 2026)

    assert rows["asid"].tolist() == [1101, 8555]
    assert rows["year"].tolist() == [2026, 2026]
    assert pd.isna(rows.loc[0, COLUMN])
    assert rows.loc[1, COLUMN] == 0.31
    # A soum with no clear pixel comes back without "mean" at all. If no soum
    # had one, the column would hold None, not numbers, without astype.
    assert to_rows([{"asid": 1101}], 2026)[COLUMN].dtype == float


def made_up_soum_year() -> pd.DataFrame:
    """One soum in 1985 and 2024, with the release's NDVI at 0.9.

    NDVI comes before the census, as in the real soum_year, so a merge that
    moved it to the end would show.
    """
    return pd.DataFrame(
        {
            "asid": [1101, 1101],
            "year": [1985, 2024],
            COLUMN: [0.9, 0.9],
            "census_dec_total": [5000.0, 6000.0],
        }
    )


def made_up_greenness(asids: list[int], years: list[int]) -> pd.DataFrame:
    """Our NDVI for each (asid, year) pair, every value 0.3."""
    return pd.DataFrame({"asid": asids, "year": years, COLUMN: 0.3})


def test_add_greenness_replaces_the_releases_ndvi_in_every_year():
    soum_year = made_up_soum_year()

    combined = add_greenness(soum_year, made_up_greenness([1101], [2024]))

    # 1985: ours has none, and the release's 0.9 is gone too. 2024: ours.
    assert pd.isna(combined.loc[0, COLUMN])
    assert combined.loc[1, COLUMN] == 0.3
    assert combined["census_dec_total"].tolist() == [5000.0, 6000.0]
    assert combined.columns.tolist() == soum_year.columns.tolist()


def test_add_greenness_adds_no_row_for_a_year_soum_year_lacks():
    greenness = made_up_greenness([1101, 1101], [2024, 2027])

    combined = add_greenness(made_up_soum_year(), greenness)

    assert combined["year"].tolist() == [1985, 2024]


def test_greenness_for_an_unknown_soum_raises():
    with pytest.raises(ValueError, match="9999"):
        add_greenness(made_up_soum_year(), made_up_greenness([9999], [2024]))


def test_read_greenness_without_files_says_what_to_run(tmp_path):
    with pytest.raises(
        FileNotFoundError, match="uv run python -m manul_ml.data greenness"
    ):
        read_greenness(tmp_path)
