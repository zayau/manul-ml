"""Checks of the features on the real data. They skip until it is all there.

They need the release (`uv run python -m manul_ml.data fetch FOLDER`), the NSO's tables
(`uv run python -m manul_ml.data nso`), and the weather and greenness from Earth Engine
(`uv run python -m manul_ml.data weather` and `uv run python -m manul_ml.data greenness`). CI has none of them, so CI
skips them; run them on your machine.
"""

import pandas as pd
import pytest

from manul_ml import paths
from manul_ml.availability import ISSUES
from manul_ml.data.build import build, build_features
from manul_ml.data.greenness import add_greenness, read_greenness
from manul_ml.data.nso import add_nso, read_nso
from manul_ml.data.readers import read_soum_year, read_soums
from manul_ml.data.release import FILES
from manul_ml.data.weather import add_weather, read_weather
from manul_ml.features import FIRST_WINTER_END_YEAR, feature_table, leaked_features
from manul_ml.labels import winter_losses

RELEASE_FETCHED = all((paths.RAW_DIR / name).exists() for name in FILES)
NSO_DOWNLOADED = (paths.NSO_DIR / "manifest.json").exists()
# Both Earth Engine downloads: uv run python -m manul_ml.data weather and uv run python -m manul_ml.data greenness.
EARTH_ENGINE_DOWNLOADED = any(paths.ERA5_DIR.glob("*.parquet")) and any(
    paths.LANDSAT_DIR.glob("*.parquet")
)

pytestmark = pytest.mark.skipif(
    not (RELEASE_FETCHED and NSO_DOWNLOADED and EARTH_ENGINE_DOWNLOADED),
    reason="needs the release, the NSO tables, the weather and the greenness; run"
    " `uv run python -m manul_ml.data fetch FOLDER`, `uv run python -m manul_ml.data nso`, `uv run python -m manul_ml.data weather` and"
    " `uv run python -m manul_ml.data greenness`",
)

# The last winter with a census after it, from the NSO: 2024-25.
LAST_WINTER_END_YEAR = 2025
WINTERS = range(FIRST_WINTER_END_YEAR, LAST_WINTER_END_YEAR + 1)  # 44 winters


@pytest.fixture(scope="module")
def soum_year():
    """soum_year as build writes it: release, NSO tables, weather and greenness."""
    soum_year = add_weather(add_nso(read_soum_year(), read_nso()), read_weather())
    return add_greenness(soum_year, read_greenness())


@pytest.fixture(scope="module")
def soums():
    return read_soums()


@pytest.fixture(scope="module")
def features(soum_year, soums):
    return feature_table(soum_year, soums)


@pytest.fixture(scope="module")
def january(features):
    """The 1 January forecasts: every feature, autumn included."""
    return features[features["issue"] == "jan"]


def test_one_row_per_soum_winter_and_issue(features):
    # The last winter is the one after the newest row year in the weather:
    # 2027 today, and 2028 once December's download adds autumn 2026.
    winters = features["winter"].nunique()
    assert features["winter"].max() == read_weather()["year"].max() + 1
    assert len(features) == 339 * winters * len(ISSUES)  # 31,188 today
    assert not features.duplicated(["asid", "winter", "issue"]).any()


def test_build_features_round_trip(tmp_path, features):
    build(out_dir=tmp_path)

    [features_path] = build_features(tmp_path)

    written = pd.read_parquet(features_path)
    assert written["zone"].dtype == "category"
    pd.testing.assert_frame_equal(written, features)


# Two stacked parametrize decorators: one test for every winter x issue pair.
@pytest.mark.parametrize("issue", ISSUES)
@pytest.mark.parametrize("winter_end_year", WINTERS)
def test_real_forecast_reads_nothing_unpublished(
    soum_year, soums, winter_end_year, issue
):
    assert leaked_features(soum_year, soums, winter_end_year, issue) == []


def test_brown_summers_come_before_dzud_winters(january, soum_year):
    # Mean greenness of the summer before each winter, against the share of
    # soums with a dzud that winter. Measured: -0.60. With greenness one
    # summer off it is -0.19 or -0.32, so this also checks that each summer
    # is lined up with the winter that follows it.
    greenness = january.groupby("winter")["ndvi_pct_normal"].mean()
    dzud_share = winter_losses(soum_year).groupby("winter")["dzud"].mean()
    both = pd.concat(
        {"greenness": greenness, "dzud_share": dzud_share.astype(float)},
        axis=1,
        join="inner",
    ).dropna()

    correlation = both["greenness"].corr(both["dzud_share"], method="spearman")

    assert correlation < -0.5


@pytest.mark.parametrize("winter_end_year", [2010, 2024])
def test_snowy_autumn_before_dzud_winter(january, winter_end_year):
    # Autumns 2009 and 2023 both had above-normal snow cover in the snowiest
    # third of winters.
    snow_anom = january.groupby("winter")["autumn_snow_cover_anom"].mean().dropna()

    assert winter_end_year in snow_anom.nlargest(len(snow_anom) // 3).index
