"""Landsat greenness per soum, from Google Earth Engine: ``uv run python -m manul_ml.data greenness``.

The release's NDVI stops in 2024, and it isn't adjusted across satellites, so
its Landsat 5 and 7 summers read lower than its Landsat 8 ones. This works out
the same column, ndvi_landsat, for every summer from 1986, from Landsat 5, 7,
8 and 9, with 5 and 7 adjusted to match 8. Past and present are then measured
the same way. It writes one file per row year to data/raw/landsat.

Earth Engine is the optional weather extra: ``uv sync --extra weather``.
"""

from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd

from manul_ml import paths
from manul_ml.data.weather import WeatherError, soum_collection

COLUMN = "ndvi_landsat"

# Each Landsat collection: its red band, its near-infrared band, whether it is
# adjusted to match Landsat 8, and the summers it is used for. Landsat 8 added
# a blue band at the start, so on 8 and 9 red and NIR are bands 4 and 5.
SENSORS = {
    "LANDSAT/LT05/C02/T1_L2": ("SR_B3", "SR_B4", True, range(1984, 2012)),
    # Landsat 7 stops after 2021: Landsat 9 takes over its revisits from
    # 2022, and by then its orbit had drifted to an earlier, lower-sun hour.
    "LANDSAT/LE07/C02/T1_L2": ("SR_B3", "SR_B4", True, range(1999, 2022)),
    "LANDSAT/LC08/C02/T1_L2": ("SR_B4", "SR_B5", False, range(2013, 2100)),
    "LANDSAT/LC09/C02/T1_L2": ("SR_B4", "SR_B5", False, range(2021, 2100)),
}

# Added to Landsat 5 and 7 NDVI, so they read like Landsat 8. As measured over
# the same soums in the same summer, Landsat 7 minus Landsat 8 was -0.038 and
# -0.037 (2014, 2020) in the 45 soums with lakes or dark ground, and -0.037 in
# both years in the other 294: one constant fits everywhere. Landsat 5 reads
# like Landsat 7 (0.006 lower on average in 2002, 2007 and 2010).
#
# Not Roy et al.'s (2016) reflectance coefficients: their +0.041 on NIR turns
# dark surfaces green (clear water from NDVI -0.50 to +0.20), so lake soums
# read greener while Landsat 7 flew and stepped down when it left in 2022.
LANDSAT_7_TO_8_NDVI = 0.037

# Earth Engine works at 250 m from its averaged copies of the 30 m pixels:
# about 70 times fewer cells, so each summer takes about a minute.
SCALE_M = 250
# Splits the work into smaller tiles, so a big soum doesn't run out of memory.
TILE_SCALE = 4

# The first summer, as in the release: its Landsat NDVI has only 4 soums in 1985.
FIRST_YEAR = 1986


def summer_dates(row_year: int) -> tuple[date, date]:
    """1 June of ``row_year``, and the day after summer's last, 1 September.

    The end is exclusive, like Earth Engine's filterDate.
    """
    return date(row_year, 6, 1), date(row_year, 9, 1)


def summer_over(row_year: int, today: date) -> bool:
    """Whether ``row_year``'s summer can be downloaded on ``today``.

    Landsat's processed scenes arrive a few weeks after they are taken, so
    this waits until 1 October. A summer missing its August would read as
    browner than it was.
    """
    return today >= date(row_year, 10, 1)


def sensors_for(row_year: int) -> list[str]:
    """The Landsat collections used for ``row_year``'s summer."""
    return [
        collection for collection, (*_, years) in SENSORS.items() if row_year in years
    ]


def to_rows(properties: list[dict], row_year: int) -> pd.DataFrame:
    """One row per soum: asid, year and COLUMN.

    ``properties`` are Earth Engine's results, one dict per soum. For a
    one-band image, Earth Engine names the soum's mean "mean". A soum with no
    clear pixel all summer has none: astype(float) turns its None into NaN.
    """
    rows = [
        {
            "asid": int(soum["asid"]),
            "year": row_year,
            COLUMN: soum.get("mean"),
        }
        for soum in properties
    ]
    table = pd.DataFrame(rows, columns=["asid", "year", COLUMN]).astype({COLUMN: float})
    return table.sort_values("asid", kind="stable").reset_index(drop=True)


def clear_ndvi(image, red: str, nir: str, adjust: bool):
    """One scene's NDVI, at clear land pixels only.

    A pixel counts when QA_PIXEL flags none of fill, dilated cloud, cirrus,
    cloud, cloud shadow, snow and water, neither band is saturated, and both
    reflectances are above 0 and at most 1. ``adjust`` adds
    LANDSAT_7_TO_8_NDVI. Adapted from the desertification study's
    _clear_landsat.
    """
    import ee

    # Stored as whole numbers; the scale and offset give reflectance from 0 to 1.
    bands = image.select([red, nir], ["red", "nir"]).multiply(0.0000275).add(-0.2)
    # Bits 0 to 5 of QA_PIXEL are fill, dilated cloud, cirrus, cloud, cloud
    # shadow and snow; bit 7 is water. Lakes aren't pasture, and one that
    # grows or shrinks would change a soum's greenness with no change in grass.
    unflagged = image.select("QA_PIXEL").bitwiseAnd(0b10111111).eq(0)
    # In QA_RADSAT, bit n - 1 is set where band n is saturated: SR_B4 is bit 3.
    saturated_bits = sum(1 << (int(band[-1]) - 1) for band in (red, nir))
    unsaturated = image.select("QA_RADSAT").bitwiseAnd(saturated_bits).eq(0)
    # The smaller of the two bands' checks: 1 only where both are in range.
    in_range = bands.gt(0).And(bands.lte(1)).reduce(ee.Reducer.min())
    bands = bands.updateMask(unflagged.And(unsaturated).And(in_range))
    ndvi = bands.normalizedDifference(["nir", "red"])
    if adjust:
        ndvi = ndvi.add(LANDSAT_7_TO_8_NDVI)
    # Earth Engine tracks each band's range of values, and adding 0.037 moves
    # it from -1..1 to -0.963..1.037. Scenes merged into one collection must
    # share one type, so every scene is cast to a plain float.
    return ndvi.rename("ndvi").toFloat()


def one_sensor_ndvi(collection: str, row_year: int, region):
    """NDVI of each scene one Landsat took over ``region`` in ``row_year``'s summer.

    Its own function, so each collection's map gets its own red, nir and adjust.
    """
    import ee

    red, nir, adjust, _ = SENSORS[collection]
    start, end = summer_dates(row_year)
    return (
        ee.ImageCollection(collection)
        .filterBounds(region)
        .filterDate(str(start), str(end))
        .map(lambda image: clear_ndvi(image, red, nir, adjust))
    )


def summer_image(row_year: int, region):
    """Mean NDVI over ``row_year``'s summer: every clear pixel of every scene.

    The mean, as in the release's column ("not adjusted, mean"). Only the
    Landsats of sensors_for are used; one with no scenes adds nothing.
    """
    import ee

    scenes = ee.ImageCollection([])
    for collection in sensors_for(row_year):
        scenes = scenes.merge(one_sensor_ndvi(collection, row_year, region))
    return scenes.mean()


def download_greenness(
    first: int = FIRST_YEAR,
    last: int | None = None,
    refresh: bool = False,
    out_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> list[Path]:
    """Download the summers ``first`` to ``last``, one Parquet file each.

    ``last`` defaults to this year. A summer is skipped when its file exists,
    unless ``refresh``, and when it isn't over yet (see summer_over). Each
    takes about a minute, and a run that stops halfway picks up where it left
    off. Returns the files written.
    """
    # Imported here, not at the top: Earth Engine is the optional weather
    # extra, and the tests, CI and the other data commands run without it.
    try:
        import ee
    except ImportError as err:
        raise WeatherError(
            "Earth Engine is not installed. Run: uv sync --extra weather"
        ) from err
    today = date.today()
    last = last if last is not None else today.year
    out_dir = Path(out_dir) if out_dir is not None else paths.LANDSAT_DIR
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
        borders = soum_collection(soums)
        # The box around all 339 soums: a scene is used if it touches the box.
        region = borders.geometry().bounds()
        for row_year in range(first, last + 1):
            path = out_dir / f"{row_year}.parquet"
            if path.exists() and not refresh:
                continue
            if not summer_over(row_year, today):
                continue
            features = (
                summer_image(row_year, region)
                .reduceRegions(
                    collection=borders,
                    reducer=ee.Reducer.mean(),
                    scale=SCALE_M,
                    tileScale=TILE_SCALE,
                )
                .getInfo()["features"]
            )
            properties = [feature["properties"] for feature in features]
            to_rows(properties, row_year).to_parquet(path, index=False)
            written.append(path)
    except ee.EEException as err:
        raise WeatherError(f"Earth Engine failed: {err}") from err
    return written


def read_greenness(landsat_dir: Path | None = None) -> pd.DataFrame:
    """Every downloaded summer in one table: asid, year and COLUMN."""
    landsat_dir = Path(landsat_dir) if landsat_dir is not None else paths.LANDSAT_DIR
    # Sorted by name, so by year: glob returns files in no fixed order.
    files = sorted(landsat_dir.glob("*.parquet"))
    if not files:
        # FileNotFoundError is an OSError, which uv run python -m manul_ml.data already prints as
        # one line, so this needs no new handling.
        raise FileNotFoundError(
            f"no greenness in {landsat_dir}. Run uv run python -m manul_ml.data greenness."
        )
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def add_greenness(soum_year: pd.DataFrame, greenness: pd.DataFrame) -> pd.DataFrame:
    """soum_year with its ndvi_landsat taken from ``greenness``, every year.

    The release's column isn't adjusted across satellites, so its Landsat 5
    and 7 summers read lower than its Landsat 8 ones, and it stops in 2024.
    It is dropped, not mixed with ours, so every year is measured the same
    way. A year ours doesn't have, such as 1985, is left empty.

    Keeps soum_year's rows and column order. Unlike add_weather, it adds no
    rows: the weather already adds the newest year, and a year with
    greenness but no weather row would be a half-empty row.
    """
    # A soum missing from soum_year would be a soum the rest of Manul lacks.
    unknown = sorted(set(greenness["asid"]) - set(soum_year["asid"]))
    if unknown:
        raise ValueError(f"greenness for soums not in soum_year: {unknown}")
    # Drop first, so the release's values go instead of sitting beside ours as
    # _x and _y. how="left" keeps exactly soum_year's rows, in their order.
    combined = soum_year.drop(columns=[COLUMN]).merge(
        greenness[["asid", "year", COLUMN]],
        on=["asid", "year"],
        how="left",
        validate="one_to_one",
    )
    return combined[soum_year.columns]
