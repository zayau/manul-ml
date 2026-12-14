"""When each number in soum_year becomes available to a forecast.

Each winter gets three forecasts: the first plan on 1 November, an early-winter
update on 1 December (with autumn snow), and a mid-winter update on 1 January
(with December snow and cold). A forecast may only use numbers that had been
published by the day it goes out.

soum_year holds every year side by side, so a feature can easily read a
number from the future by mistake. A backtest that does so scores better than
any real forecast could, and the model then fails its first real winter.

This module answers two questions:

- When does each forecast go out? ``issue_date``.
- From what day may a forecast use a given number? ``available_from``.

``randomize_unavailable`` uses the second to catch mistakes. The test builds
the features twice: once from the real table, and once from a copy in which
every number not yet available is replaced by random noise. A feature that
only reads available numbers comes out the same both times.

A winter is named by the year it ends, as in the ``winter`` column of
dzud_labels.parquet: winter 2010 is the 2009-10 winter, December 2009 to
February 2010.
"""

from datetime import date

import numpy as np
import pandas as pd

# The three forecasts made for each winter, by the month they go out.
ISSUES = ("nov", "dec", "jan")


def issue_date(winter_end_year: int, issue: str) -> date:
    """The day a forecast for the winter ending in ``winter_end_year`` goes out.

    For winter 2010 (the 2009-10 winter, December 2009 to February 2010):

    - ``issue_date(2010, "nov")`` is 1 November 2009, the first plan, made
      before the winter starts.
    - ``issue_date(2010, "dec")`` is 1 December 2009, after autumn ends.
    - ``issue_date(2010, "jan")`` is 1 January 2010, after December ends.
    """
    if issue == "nov":
        return date(winter_end_year - 1, 11, 1)
    if issue == "dec":
        return date(winter_end_year - 1, 12, 1)
    if issue == "jan":
        return date(winter_end_year, 1, 1)
    raise ValueError(f"unknown issue {issue!r}; expected one of {ISSUES}")


def available_from(column: str, row_year: int) -> date:
    """The first day a forecast may use the value of ``column`` in row ``row_year``.

    ``row_year`` is the ``year`` column of soum_year. It is not always the year
    the number describes: the autumn in row 2010 is autumn 2009.

    Each rule below says what the column measures, which months the row
    covers, and when that is published. A forecast issued on the returned day
    or later may use the value.

    Raises ValueError for a column with no rule. A column added to soum_year
    later then can't reach a feature until someone decides when it is
    available.
    """
    # census_dec_*: herd size by species, counted in the national livestock
    # census in December of row_year. The NSO publishes it in mid-January:
    # the December 2024 census came out on 16 January 2025.
    if column.startswith("census_dec_"):
        return date(row_year + 1, 2, 1)

    # deaths_*, young_* and herder_households: adult animals that died over
    # row_year, young animals raised in row_year, and households that herd.
    # The NSO reports them with the December census, so they come out with it.
    # No feature reads them yet, but randomize_unavailable checks every column.
    if column.startswith(("deaths_", "young_")) or column == "herder_households":
        return date(row_year + 1, 2, 1)

    # survey_jun_*: herd size by species from the June survey of row_year,
    # published in mid-July.
    if column.startswith("survey_jun_"):
        return date(row_year, 8, 1)

    # ndvi_*: how green the pasture was over the summer (June to August of
    # row_year), measured from satellite images. Complete once summer ends.
    if column.startswith("ndvi_"):
        return date(row_year, 9, 1)

    # wr_* and sr_*: weather over one season on the soum's winter-spring range
    # (wr_) or its summer-autumn range (sr_), such as wr_autumn_snowfall_mm.
    # Complete once that season ends.
    if column.startswith(("wr_", "sr_")):
        season = column.split("_")[1]  # "autumn" from "wr_autumn_snowfall_mm"
        if season == "autumn":
            # Row y holds the autumn that leads into winter y: September to
            # November of y-1. It is not over on 1 November, so only the
            # December and January forecasts can use it.
            return date(row_year - 1, 12, 1)
        if season == "dec":
            # Row y holds December of y-1, leading into winter y. It is not
            # over until 31 December, so only the January forecast can use it.
            return date(row_year, 1, 1)
        if season == "winter":
            # December of y-1 to February of y.
            return date(row_year, 3, 1)
        if season == "spring":
            # March to May of y.
            return date(row_year, 6, 1)
        if season == "summer":
            # June to August of y.
            return date(row_year, 9, 1)

    raise ValueError(f"no rule for when {column!r} is available; add one here")


def randomize_unavailable(
    soum_year: pd.DataFrame, as_of: date, seed: int = 0
) -> pd.DataFrame:
    """A copy of ``soum_year`` as a forecast on ``as_of`` must not see it.

    Every value not yet available on ``as_of`` (see ``available_from``) is
    replaced by a random number. Values that are available stay exactly as
    they were. The input table is not changed.

    Random numbers, not NaN: a 10-year mean skips NaN, so a mean that wrongly
    included future years could come out unchanged and hide the mistake. A
    random number always changes it.
    """
    # A fixed seed gives the same random numbers on every run, so a failing
    # test fails the same way each time.
    rng = np.random.default_rng(seed)
    randomized = soum_year.copy()

    # Every row of one year has the same availability, so check each of the
    # 55 years once instead of each of the 18,645 rows.
    years = randomized["year"].unique()

    # asid and year say which soum and year a row is; they are not data.
    for column in randomized.columns.drop(["asid", "year"]):
        unavailable_years = [
            year for year in years if available_from(column, year) > as_of
        ]
        rows = randomized["year"].isin(unavailable_years)

        # The noise only has to differ from the real numbers, so the range 0 to
        # 1000 is arbitrary. astype gives it the column's own number type:
        # pandas 3 won't put 64-bit floats into one of the float32 columns.
        noise = rng.uniform(0, 1000, size=rows.sum())
        randomized.loc[rows, column] = noise.astype(randomized[column].dtype)
    return randomized
