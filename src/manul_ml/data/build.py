"""Build Manul's tables, labels, features and maps from every downloaded source."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

from manul_ml import paths
from manul_ml.data.greenness import add_greenness, read_greenness
from manul_ml.data.nso import CREDIT, add_nso, read_bags, read_insurance, read_nso
from manul_ml.data.readers import read_soum_year, read_soums
from manul_ml.data.release import DOI
from manul_ml.data.weather import add_weather, read_weather
from manul_ml.features import feature_table
from manul_ml.labels import winter_deaths, winter_losses
from manul_ml.maps import dzud_map

# The two winters the label map shows: the 2009-10 and 2023-24 dzuds.
MAP_WINTERS = (2010, 2024)

# Printed on the map. CC BY asks for the NSO's credit wherever its numbers
# appear, and the PNG is shared on its own, away from any README.
MAP_CREDIT = f"Herd counts: Purevjav et al. (2025), doi:{DOI}, CC0. {CREDIT}"


def build(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    nso_dir: Path | None = None,
    era5_dir: Path | None = None,
    landsat_dir: Path | None = None,
) -> list[Path]:
    """Write the processed tables and return their paths.

    soum_year is the release with the NSO's tables and our weather added. The
    NSO's census fills the years the release lacks, and its deaths, young
    animals and herder households become new columns (see
    ``data.nso.add_nso``). The four weather columns the features read come
    from ERA5-Land for every year, which adds a row for each year only the
    weather has, such as 2026 (see ``data.weather.add_weather``). Greenness,
    ndvi_landsat, comes from Landsat for every year, adjusted across
    satellites (see ``data.greenness.add_greenness``).

    ``raw_dir`` defaults to ``paths.RAW_DIR``, ``nso_dir`` to ``paths.NSO_DIR``,
    ``era5_dir`` to ``paths.ERA5_DIR``, ``landsat_dir`` to
    ``paths.LANDSAT_DIR`` and ``out_dir`` to ``paths.PROCESSED_DIR``. Tests
    pass a temporary folder instead.
    """
    out_dir = Path(out_dir) if out_dir is not None else paths.PROCESSED_DIR
    nso_dir = Path(nso_dir) if nso_dir is not None else paths.NSO_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    soum_year_path = out_dir / "soum_year.parquet"
    soums_path = out_dir / "soums.geoparquet"
    soum_year = add_nso(read_soum_year(raw_dir), read_nso(nso_dir))
    soum_year = add_weather(soum_year, read_weather(era5_dir))
    soum_year = add_greenness(soum_year, read_greenness(landsat_dir))
    # index=False: the row numbers carry no meaning, so don't store them.
    soum_year.to_parquet(soum_year_path, index=False)
    # A GeoDataFrame writes GeoParquet: outlines as binary geometry plus the
    # CRS, so geopandas.read_parquet gives back the same GeoDataFrame.
    read_soums(raw_dir).to_parquet(soums_path, index=False)
    written = [soum_year_path, soums_path]
    bags_dir = nso_dir / "bags"
    if (bags_dir / "manifest.json").exists():
        bags_path = out_dir / "bags.parquet"
        read_bags(bags_dir).to_parquet(bags_path, index=False)
        written.append(bags_path)
    insurance_dir = nso_dir / "insurance"
    if (insurance_dir / "manifest.json").exists():
        insurance_path = out_dir / "insurance.parquet"
        read_insurance(insurance_dir).to_parquet(insurance_path, index=False)
        written.append(insurance_path)
    return written


def read_processed(processed_dir: Path) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Read the two tables ``build`` writes: soum_year and the soum outlines.

    Every later step starts from these. If either file is missing, raises
    FileNotFoundError naming the command that makes it, which the command
    line prints as one line instead of a traceback.
    """
    soum_year_path = processed_dir / "soum_year.parquet"
    soums_path = processed_dir / "soums.geoparquet"
    for path in (soum_year_path, soums_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run uv run python -m manul_ml.data build."
            )
    return pd.read_parquet(soum_year_path), gpd.read_parquet(soums_path)


def build_labels(
    processed_dir: Path | None = None, reports_dir: Path | None = None
) -> list[Path]:
    """Write dzud_labels.parquet and a map of two winters, and return their paths.

    The table holds both labels, one row per soum and winter: the herd loss
    (``labels.winter_losses``) and the deaths (``labels.winter_deaths``).

    Reads soum_year.parquet and soums.geoparquet from ``processed_dir``
    (default ``paths.PROCESSED_DIR``) and writes the map to ``reports_dir``
    (default ``paths.REPORTS_DIR``). Tests pass temporary folders instead.
    """
    processed_dir = (
        Path(processed_dir) if processed_dir is not None else paths.PROCESSED_DIR
    )
    reports_dir = Path(reports_dir) if reports_dir is not None else paths.REPORTS_DIR
    soum_year, soums = read_processed(processed_dir)

    # Both tables have one row per soum and winter. validate= makes the merge
    # fail if either has a soum-winter twice, instead of duplicating rows.
    labels = winter_losses(soum_year).merge(
        winter_deaths(soum_year), on=["asid", "winter"], validate="one_to_one"
    )
    labels_path = processed_dir / "dzud_labels.parquet"
    labels.to_parquet(labels_path, index=False)

    reports_dir.mkdir(parents=True, exist_ok=True)
    map_path = reports_dir / "dzud_labels.png"
    figure = dzud_map(labels, soums, MAP_WINTERS, credit=MAP_CREDIT)
    figure.savefig(map_path, dpi=150, bbox_inches="tight")
    return [labels_path, map_path]


def build_features(processed_dir: Path | None = None) -> list[Path]:
    """Write features.parquet and return its path.

    One row per soum, winter and forecast issue (1 November and 1 January),
    holding only numbers published by that issue date; see
    ``features.feature_table``. Reads from and writes to ``processed_dir``
    (default ``paths.PROCESSED_DIR``). Tests pass a temporary folder instead.
    """
    processed_dir = (
        Path(processed_dir) if processed_dir is not None else paths.PROCESSED_DIR
    )
    soum_year, soums = read_processed(processed_dir)

    features_path = processed_dir / "features.parquet"
    feature_table(soum_year, soums).to_parquet(features_path, index=False)
    return [features_path]
