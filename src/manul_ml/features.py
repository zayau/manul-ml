"""Features for each soum, winter and forecast, from numbers available on its issue date.

The work is done on grids: one row per soum, one column per year, made with
``soum_year.pivot(index="asid", columns="year", values=column)``. On a grid,
``grid.shift(k, axis=1)`` moves every value k columns to the right, so column
t holds year t-k. A rule such as "winter t reads the summer before it" is then
one shift that applies to every soum at once and can't be wrong for one row.

Each shift is chosen with ``availability.available_from`` so the 1 November
forecast can use the value, except ``DECEMBER_ONLY_FEATURES`` (available from
1 December) and ``JANUARY_ONLY_FEATURES`` (available only on 1 January).
``leaked_features`` checks that this holds.
"""

from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd

from manul_ml.availability import ISSUES, issue_date, randomize_unavailable
from manul_ml.labels import herd_wide

# Weather starts with summer 1981, so the first winter with both a summer and
# an autumn before it is 1981/82, which ends in 1982. Pre-1982 census rows
# (1970–1980) are kept only as warm-up history for herd_pct_10yr_mean. Rolling
# weather/NDVI normals come online after their min_years warm-up (snow/cold
# anomalies in 1986, summer rain in 1987, Landsat NDVI in 1990); earlier NaNs
# are median-imputed inside the model pipeline.
FIRST_WINTER_END_YEAR = 1982

# Autumn (September to November) is not over on 1 November, so these are NaN
# in the November forecast and available from 1 December.
DECEMBER_ONLY_FEATURES = ["autumn_snow_cover_anom"]

# December weather is not over until 31 December, so these are NaN in both
# November and December forecasts and available only on 1 January.
JANUARY_ONLY_FEATURES = [
    "dec_snow_cover_anom",
    "dec_snowfall_anom",
    "dec_days_below_minus30_anom",
]

# The columns that say which forecast a row is for. Every other column is a feature.
ID_COLUMNS = ["asid", "winter", "issue", "issue_date"]

# Every feature, in the order the table's columns appear.
FEATURES = [
    "summer_temp_c",
    "summer_rain_pct_normal",
    "ndvi_pct_normal",
    "herd_pct_10yr_mean",
    "herd_su_per_km2",
    *DECEMBER_ONLY_FEATURES,
    *JANUARY_ONLY_FEATURES,
    "zone",
]


def year_grid(soum_year: pd.DataFrame, column: str) -> pd.DataFrame:
    """One column of soum_year as a grid: a row per soum, a column per year."""
    return soum_year.pivot(index="asid", columns="year", values=column)


def anom_from_normal(
    values: pd.DataFrame, window_years: int = 10, min_years: int = 5
) -> pd.DataFrame:
    """Each year of a grid minus the mean of the years before it.

    Same leak-free rule as pct_of_normal, but as a difference (e.g. +12
    percentage points of snow cover above normal) so soums whose normal is
    near zero don't blow up from dividing by zero.
    """
    normal = values.T.rolling(window_years, min_periods=min_years).mean().T
    return values - normal.shift(1, axis=1)


def pct_of_normal(
    values: pd.DataFrame, window_years: int = 10, min_years: int = 5
) -> pd.DataFrame:
    """Each year of a grid as a percentage of the mean of the years before it.

    Year y is divided by the mean of years y-window_years to y-1, and is NaN
    when fewer than ``min_years`` of those have a value. The year itself is
    left out, so a dry summer can't pull its own normal down. Later years are
    never in it, so 2009 isn't compared with a normal that already knows 2015.
    """
    # rolling() works down rows, but years are columns. The first .T puts the
    # years on rows, and the second turns the result back.
    normal = values.T.rolling(window_years, min_periods=min_years).mean().T
    # The rolling mean in column y covers y-9 to y. Shifting it one column
    # right makes column y hold the mean of y-10 to y-1.
    return values / normal.shift(1, axis=1) * 100


def with_next_year(soum_year: pd.DataFrame) -> pd.DataFrame:
    """soum_year plus an empty row per soum for the year after its last.

    The 1 November forecast for that winter reads only earlier years: the
    summer and the census before it. But the grids have no column for that
    year for the shifts to fill, and this row gives them one. Only asid and
    year are set, and concat fills every other column with NaN, so nothing in
    the row can pass for data. Its autumn stays NaN, so the 1 January forecast
    for that winter is refused until the weather download adds the real row.
    """
    next_year = soum_year["year"].max() + 1
    empty = pd.DataFrame({"asid": soum_year["asid"].unique(), "year": next_year})
    return pd.concat([soum_year, empty], ignore_index=True)


def feature_grids(
    soum_year: pd.DataFrame, soums: gpd.GeoDataFrame
) -> dict[str, pd.DataFrame]:
    """Every feature that changes over time, as a grid: a row per soum, a column per winter.

    Column t holds what the forecast for winter t is allowed to see. Each
    feature is taken from an earlier year: shift(k, axis=1) moves every value
    k columns to the right, so column t holds the value from year t-k.

    k is how many years back a feature looks. Each feature looks back as few
    years as it can while still being published by its earliest issue date.
    Summer weather and NDVI look back 1 year (summer t-1 ended in August,
    available for all three issues). The herd census looks back 2 (December t-1
    isn't published until mid-January, after all three issues). Autumn and
    December weather look back 0 because row t already holds the autumn and
    December just before winter t; autumn is blanked in November, and December
    is blanked in both November and December.
    """
    summer_rain = year_grid(soum_year, "sr_summer_precip_mm")
    herd = herd_wide(soum_year, "census_dec")  # sheep units; a 0 count is NaN
    area = soums.set_index("asid")["area_km2"]

    return {
        # Summer t-1 ended on 31 August, before all three issue dates: shift 1.
        "summer_temp_c": year_grid(soum_year, "sr_summer_temp_c").shift(1, axis=1),
        "summer_rain_pct_normal": pct_of_normal(summer_rain).shift(1, axis=1),
        # Greenness over summer t-1, also complete on 1 September: shift 1.
        # Landsat data start in 1986 (1985 has only 4 soums), so ask for
        # only 3 earlier years.
        "ndvi_pct_normal": pct_of_normal(
            year_grid(soum_year, "ndvi_landsat"), min_years=3
        ).shift(1, axis=1),
        # The December t-1 census comes out in mid-January, after all three
        # issue dates, so the newest usable census is December t-2: shift 2.
        "herd_pct_10yr_mean": pct_of_normal(herd).shift(2, axis=1),
        # div(axis=0) matches area's asid index to the grid's rows. A plain
        # herd / area matches it to the columns (years) and gives all NaN.
        "herd_su_per_km2": herd.div(area, axis=0).shift(2, axis=1),
        # Row t already holds the autumn just before winter t (September to
        # November t-1): no shift. Blanked in the November forecast.
        "autumn_snow_cover_anom": anom_from_normal(
            year_grid(soum_year, "wr_autumn_snow_cover_pct")
        ),
        # Row t holds December of t-1: no shift. Blanked in November and December.
        "dec_snow_cover_anom": anom_from_normal(
            year_grid(soum_year, "wr_dec_snow_cover_pct")
        ),
        "dec_snowfall_anom": anom_from_normal(
            year_grid(soum_year, "wr_dec_snowfall_mm")
        ),
        "dec_days_below_minus30_anom": anom_from_normal(
            year_grid(soum_year, "wr_dec_days_below_minus30")
        ),
    }


def feature_table(soum_year: pd.DataFrame, soums: gpd.GeoDataFrame) -> pd.DataFrame:
    """One row per soum, winter and forecast issue, with every feature.

    Columns: ``ID_COLUMNS``, then ``FEATURES``. Winters run from
    ``FIRST_WINTER_END_YEAR`` to the year after the last year in soum_year
    (see ``with_next_year``), named by the year they end, as in
    dzud_labels.parquet.
    """
    # The empty row is added here, not in build: soum_year on disk keeps only
    # real rows. leaked_features builds this table from a randomized copy
    # too, so the row is added after the randomizing, the same way in both.
    grids = feature_grids(with_next_year(soum_year), soums)
    # stack() turns each grid into a long Series indexed by (asid, year). The
    # dict lines all the Series up on that index, one column per feature.
    table = (
        pd.DataFrame({name: grid.stack() for name, grid in grids.items()})
        .rename_axis(["asid", "winter"])
        .reset_index()
    )
    table = table[table["winter"] >= FIRST_WINTER_END_YEAR]
    # validate="many_to_one" fails loudly if a soum appears twice in soums.
    table = table.merge(
        soums[["asid", "zone"]], on="asid", how="left", validate="many_to_one"
    )

    # One copy of every row per issue.
    forecasts = []
    for issue in ISSUES:
        forecast = table.copy()
        if issue == "nov":
            forecast[[*DECEMBER_ONLY_FEATURES, *JANUARY_ONLY_FEATURES]] = np.nan
        elif issue == "dec":
            forecast[JANUARY_ONLY_FEATURES] = np.nan
        forecast["issue"] = issue
        # One date per winter, looked up for every row of that winter.
        dates = {
            winter: issue_date(winter, issue) for winter in table["winter"].unique()
        }
        # to_datetime turns Python dates (dtype object) into a pandas date
        # column, which compares and filters like any pandas date. as_unit("ms")
        # because Parquet stores dates in milliseconds: the default unit, seconds,
        # would come back from the file as milliseconds and no longer match.
        forecast["issue_date"] = pd.to_datetime(
            forecast["winter"].map(dates)
        ).dt.as_unit("ms")
        forecasts.append(forecast)

    return (
        pd.concat(forecasts)[[*ID_COLUMNS, *FEATURES]]
        .sort_values(["winter", "issue_date", "asid"])
        .reset_index(drop=True)
    )


def leaked_features(
    soum_year: pd.DataFrame,
    soums: gpd.GeoDataFrame,
    winter_end_year: int,
    issue: str,
    build_table: Callable[
        [pd.DataFrame, gpd.GeoDataFrame], pd.DataFrame
    ] = feature_table,
) -> list[str]:
    """The features of one forecast that read numbers not yet available on its issue date.

    Builds the feature table twice: from the real soum_year, and from a copy
    in which every number not yet available on the issue date is random. A
    feature that reads only available numbers is the same in both, so every
    feature that differs has leaked.

    ``build_table`` builds the table. A test can pass a deliberately leaky one
    to prove that this check can fail. This lives here, not in availability,
    because features already imports availability: the other way round would
    be a circular import.
    """
    as_of = issue_date(winter_end_year, issue)
    real = one_forecast(build_table(soum_year, soums), winter_end_year, issue)
    randomized = one_forecast(
        build_table(randomize_unavailable(soum_year, as_of), soums),
        winter_end_year,
        issue,
    )
    # Every column the builder returns, not just FEATURES, so a column added
    # to the table is checked too. equals() counts NaN in the same place as
    # equal; == says NaN != NaN.
    features = real.columns.drop(ID_COLUMNS)
    return [name for name in features if not real[name].equals(randomized[name])]


def one_forecast(table: pd.DataFrame, winter_end_year: int, issue: str) -> pd.DataFrame:
    """The rows of a feature table for one winter and issue."""
    rows = (table["winter"] == winter_end_year) & (table["issue"] == issue)
    return table[rows].reset_index(drop=True)
