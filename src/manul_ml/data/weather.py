"""ERA5-Land weather per soum, from Google Earth Engine: ``uv run python -m manul_ml.data weather``.

The release's weather stops in 2024. The forecast for winter 2026-27 needs
summer 2026 and autumn 2026, so this downloads the same four inputs from the
source the release used, ERA5-Land, averaged over each soum. It writes one
file per row year to data/raw/era5land, with the release's column names,
so 1981-2024 can be checked against the release before later years are used.

Earth Engine is an optional extra: ``uv sync --extra weather``.
"""

import json
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from manul_ml import paths

# ERA5-Land, one image per day. Daily data lags about a week, so November is
# in by early December, in time for the 1 January forecast.
COLLECTION = "ECMWF/ERA5_LAND/DAILY_AGGR"

# ERA5-Land's grid cell, 0.1 degree: about 11 km.
SCALE_M = 11132

# The soum borders are simplified to about 500 m before they are sent: in full
# they are 25 MB of GeoJSON, over Earth Engine's request limit; simplified,
# 0.8 MB. 500 m is nothing next to an 11 km grid cell.
SIMPLIFY_DEG = 0.005

# Each column: its season, the ERA5-Land band, and how the season's days are
# combined. The names are the release's, so the files line up with soum_year.
COLUMNS = {
    "sr_summer_precip_mm": ("summer", "total_precipitation_sum", "sum"),
    "sr_summer_temp_c": ("summer", "temperature_2m", "mean"),
    "wr_autumn_snowfall_mm": ("autumn", "snowfall_sum", "sum"),
    "wr_autumn_snow_cover_pct": ("autumn", "snow_cover", "mean"),
    "wr_dec_snow_cover_pct": ("dec", "snow_cover", "mean"),
    "wr_dec_snowfall_mm": ("dec", "snowfall_sum", "sum"),
    "wr_dec_days_below_minus30": ("dec", "temperature_2m_min", "below_minus30"),
}


class WeatherError(RuntimeError):
    """Earth Engine is missing, not signed in, or failed a request."""


def season_dates(row_year: int, season: str) -> tuple[date, date]:
    """The first day of ``season`` in row ``row_year``, and the day after its last.

    The end is exclusive, like Earth Engine's filterDate. The rule is the same
    as availability.available_from: row y's summer is June to August of y,
    its autumn is September to November of y-1, and its dec is December of y-1.
    """
    if season == "summer":
        return date(row_year, 6, 1), date(row_year, 9, 1)
    if season == "autumn":
        return date(row_year - 1, 9, 1), date(row_year - 1, 12, 1)
    if season == "dec":
        return date(row_year - 1, 12, 1), date(row_year, 1, 1)
    raise ValueError(f"unknown season {season!r}; expected summer, autumn or dec")


def complete(column: str, row_year: int, last_day: date) -> bool:
    """Whether ``column``'s season in ``row_year`` has ended by ``last_day``.

    A half-downloaded summer would add up to a small total, and the model
    would read it as a drought.
    """
    season = COLUMNS[column][0]
    _, end = season_dates(row_year, season)
    return end - timedelta(days=1) <= last_day


def to_mm_and_c(column: str, value: float | None) -> float:
    """One ERA5-Land value in the release's units: mm, degrees C, or percent."""
    if value is None:
        return np.nan
    if column.endswith("_mm"):
        return value * 1000  # metres of water to millimetres
    if column.endswith("_c"):
        return value - 273.15  # kelvin to degrees C
    return value  # snow cover is already a percent


def to_rows(properties: list[dict], row_year: int, last_day: date) -> pd.DataFrame:
    """One row per soum: asid, year and the four columns, in the release's units.

    ``properties`` are Earth Engine's results, one dict per soum. A column
    whose season isn't complete by ``last_day`` is left NaN.
    """
    rows = []
    for soum in properties:
        row = {"asid": int(soum["asid"]), "year": row_year}
        for column in COLUMNS:
            ready = complete(column, row_year, last_day)
            row[column] = to_mm_and_c(column, soum.get(column)) if ready else np.nan
        rows.append(row)
    table = pd.DataFrame(rows, columns=["asid", "year", *COLUMNS])
    return table.sort_values("asid", kind="stable").reset_index(drop=True)


def soum_collection(soums: gpd.GeoDataFrame):
    """The soum borders as an Earth Engine FeatureCollection, simplified."""
    import ee

    simple = soums[["asid", "geometry"]].assign(
        geometry=soums.geometry.simplify(SIMPLIFY_DEG)
    )
    return ee.FeatureCollection(json.loads(simple.to_json()))


def year_image(row_year: int, columns: list[str]):
    """One image with a band per column: its season's days summed or averaged.

    Only ask for complete columns: a season that isn't over yet would come
    back as a partial total.
    """
    import ee

    bands = []
    for column in columns:
        season, band, combine = COLUMNS[column]
        start, end = season_dates(row_year, season)
        days = ee.ImageCollection(COLLECTION).filterDate(str(start), str(end))
        days = days.select(band)
        if combine == "sum":
            combined = days.sum()
        elif combine == "below_minus30":
            # -30 °C = 243.15 K; count how many days dipped below it.
            combined = days.map(lambda img: img.lt(243.15)).sum()
        else:
            combined = days.mean()
        bands.append(combined.rename(column))
    return ee.Image.cat(bands)


def last_day() -> date:
    """The newest day in the collection."""
    import ee

    newest = ee.ImageCollection(COLLECTION).aggregate_max("system:time_start")
    return date.fromisoformat(ee.Date(newest).format("YYYY-MM-dd").getInfo())


def download_weather(
    first: int = 1981,
    last: int = 2027,
    refresh: bool = False,
    out_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> list[Path]:
    """Download row years ``first`` to ``last``, one Parquet file each.

    A year whose file exists is skipped unless ``refresh``: a run that stops
    halfway picks up where it left off, and refreshing 2027 doesn't redo the
    past. Returns the files written.
    """
    # Imported here, not at the top: Earth Engine is the optional weather
    # extra, and the tests, CI and the other data commands run without it.
    try:
        import ee
    except ImportError as err:
        raise WeatherError(
            "Earth Engine is not installed. Run: uv sync --extra weather"
        ) from err
    out_dir = Path(out_dir) if out_dir is not None else paths.ERA5_DIR
    processed_dir = (
        Path(processed_dir) if processed_dir is not None else paths.PROCESSED_DIR
    )
    soums = gpd.read_parquet(
        processed_dir / "soums.geoparquet", columns=["asid", "geometry"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        ee.Initialize()
        newest = last_day()
        borders = soum_collection(soums)
        for row_year in range(first, last + 1):
            path = out_dir / f"{row_year}.parquet"
            if path.exists() and not refresh:
                continue
            ready = [c for c in COLUMNS if complete(c, row_year, newest)]
            if not ready:
                # No season of this year is over yet, such as 2027 before
                # December 2026. No file, so a later run downloads it.
                continue
            features = (
                year_image(row_year, ready)
                .reduceRegions(
                    collection=borders, reducer=ee.Reducer.mean(), scale=SCALE_M
                )
                .getInfo()["features"]
            )
            properties = [feature["properties"] for feature in features]
            to_rows(properties, row_year, newest).to_parquet(path, index=False)
            written.append(path)
    except ee.EEException as err:
        raise WeatherError(f"Earth Engine failed: {err}") from err
    return written


def read_weather(era5_dir: Path | None = None) -> pd.DataFrame:
    """Every downloaded year in one table: asid, year and the four columns.

    Reads the files uv run python -m manul_ml.data weather wrote to ``era5_dir`` (default
    ``paths.ERA5_DIR``), oldest year first.
    """
    era5_dir = Path(era5_dir) if era5_dir is not None else paths.ERA5_DIR
    # Sorted by name, so by year: glob returns files in no fixed order.
    files = sorted(era5_dir.glob("*.parquet"))
    if not files:
        # FileNotFoundError is an OSError, which uv run python -m manul_ml.data already prints as
        # one line, so this needs no new handling.
        raise FileNotFoundError(
            f"no weather in {era5_dir}. Run uv run python -m manul_ml.data weather."
        )
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def add_weather(soum_year: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """soum_year with its four weather columns taken from ``weather``.

    The release measured these four over each soum's grazing ranges; ours
    average the whole soum. The two rise and fall together, but in one soum
    ours can sit 70 mm of summer rain above the release every year. Mixing
    them would measure the past and the present with different rulers, so the
    release's four are dropped and ours are used for every year. The release's
    other weather columns stay, but no feature reads them.

    Keeps soum_year's column order. A year in ``weather`` but not in
    soum_year, such as 2026, becomes a new row with no census.
    """
    # A soum missing from soum_year would become a new soum in the merge below.
    unknown = sorted(set(weather["asid"]) - set(soum_year["asid"]))
    if unknown:
        raise ValueError(f"weather for soums not in soum_year: {unknown}")
    # Drop first, so the release's values go instead of sitting beside ours as
    # _x and _y. errors="ignore" because new columns (wr_dec_*) aren't in the
    # release. how="outer" keeps years only the weather has (e.g. 2026/2027).
    present = [c for c in COLUMNS if c in weather.columns]
    combined = soum_year.drop(columns=present, errors="ignore").merge(
        weather[["asid", "year", *present]],
        on=["asid", "year"],
        how="outer",
        validate="one_to_one",
    )
    new_cols = [c for c in present if c not in soum_year.columns]
    return combined[[*soum_year.columns, *new_cols]].sort_values(
        ["asid", "year"], ignore_index=True
    )
