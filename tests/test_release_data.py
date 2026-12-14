"""Checks on the real release. They skip until `uv run python -m manul_ml.data fetch` has run.

CI has no copy of the release, so CI skips them; run them on your machine.
"""

import re

import geopandas as gpd
import pytest
import shapely

from manul_ml import paths
from manul_ml.data.build import build
from manul_ml.data.readers import check_herd_timing, read_soum_year, read_soums
from manul_ml.data.release import FILES

pytestmark = pytest.mark.skipif(
    not all((paths.RAW_DIR / name).exists() for name in FILES),
    reason="release not fetched; run `uv run python -m manul_ml.data fetch FOLDER`",
)


# scope="module": read each table once for all the tests below, not once per test.
@pytest.fixture(scope="module")
def soum_year():
    return read_soum_year()


@pytest.fixture(scope="module")
def soums():
    return read_soums()


def test_there_are_339_soums_in_both_tables(soum_year, soums):
    assert len(soums) == 339
    assert soums["asid"].is_unique
    assert set(soums["asid"]) == set(soum_year["asid"])
    assert soum_year.groupby("year").size().eq(339).all()


def test_mongolian_names_are_repaired(soums):
    cyrillic = re.compile(r"^[А-ЯЁӨҮа-яёөү\- ]+$")
    assert soums["soum_mn"].str.match(cyrillic).all()
    assert soums["aimag_mn"].str.match(cyrillic).all()


def test_enclosed_aimag_centres_are_cut_out(soums):
    # Share of the smaller soum that each overlapping pair has in common.
    # Before the cut, five pairs share 100%; after it, only slivers remain.
    geoms = soums.geometry.to_numpy()
    a, b = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    shares = [
        shapely.intersection(geoms[i], geoms[j]).area
        / min(geoms[i].area, geoms[j].area)
        for i, j in zip(a, b)
        if i < j
    ]
    assert max(shares) < 0.001


def test_release_sheep_units_hold_the_december_before():
    gaps = check_herd_timing()
    assert gaps["year before"] < 1e-6  # millions of sheep units
    assert gaps["same year"] > 0.1


def test_national_herd_fell_from_43_5_to_32_3_million_in_the_2009_10_dzud(soum_year):
    total = soum_year.groupby("year")["census_dec_total"].sum() / 1e6
    assert round(total[2009], 1) == 43.5
    assert round(total[2010], 1) == 32.3


def test_winter_weather_is_dated_by_the_year_it_ends(soum_year):
    national = soum_year.groupby("year")[
        ["wr_winter_snowfall_mm", "wr_winter_temp_c"]
    ].mean()
    assert national["wr_winter_snowfall_mm"].idxmax() == 2024  # the 2023-24 dzud
    assert 2010 in national["wr_winter_temp_c"].nsmallest(3).index  # 2009-10


# build adds the NSO's tables, the weather and the greenness, so this one
# needs them as well as the release.
@pytest.mark.skipif(
    not (
        (paths.NSO_DIR / "manifest.json").exists()
        and any(paths.ERA5_DIR.glob("*.parquet"))
        and any(paths.LANDSAT_DIR.glob("*.parquet"))
    ),
    reason="NSO tables, weather or greenness not downloaded; run `uv run python -m manul_ml.data nso`,"
    " `uv run python -m manul_ml.data weather` and `uv run python -m manul_ml.data greenness`",
)
def test_build_writes_tables_that_read_back(tmp_path):
    soum_year_path, soums_path, *_ = build(out_dir=tmp_path)
    soums = gpd.read_parquet(soums_path)
    assert len(soums) == 339
    assert soums.crs.to_epsg() == 4326
    assert soum_year_path.stat().st_size > 1_000_000
