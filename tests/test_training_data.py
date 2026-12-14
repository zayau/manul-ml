"""Checks of the training table on the real data. They skip until it is all there.

They need the release (`uv run python -m manul_ml.data fetch FOLDER`), the NSO's tables
(`uv run python -m manul_ml.data nso`), and the weather and greenness from Earth Engine
(`uv run python -m manul_ml.data weather` and `uv run python -m manul_ml.data greenness`). CI has none of them, so CI
skips them; run them on your machine.
"""

import pandas as pd
import pytest

from manul_ml import paths
from manul_ml.availability import ISSUES
from manul_ml.data.build import build, build_features, build_labels
from manul_ml.data.release import FILES
from manul_ml.features import FIRST_WINTER_END_YEAR
from manul_ml.training import LABELS, read_training_table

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


@pytest.fixture(scope="module")
def processed_dir(tmp_path_factory):
    """A fresh build of every table read_training_table reads, about 4 s.

    Built here, not read from data/processed, so a stale table there can't
    decide the result.
    """
    folder = tmp_path_factory.mktemp("processed")
    build(out_dir=folder)
    build_labels(folder, reports_dir=folder)
    build_features(folder)
    return folder


@pytest.fixture(scope="module")
def training(processed_dir):
    return read_training_table(processed_dir)


def soum_winters(table: pd.DataFrame) -> int:
    return len(table.drop_duplicates(["asid", "winter"]))


def test_each_soum_winter_has_one_row_per_issue_with_the_same_labels(training):
    issues_per_soum_winter = training.groupby(["asid", "winter"])["issue"].nunique()
    assert (issues_per_soum_winter == len(ISSUES)).all()
    assert len(training) == soum_winters(training) * len(ISSUES)

    # The labels of each soum-winter, once from each issue's rows.
    by_issue = [
        training[training["issue"] == issue]
        .set_index(["asid", "winter"])[list(LABELS)]
        .sort_index()
        for issue in ISSUES
    ]
    # assert_frame_equal counts <NA> in the same place as equal.
    for other in by_issue[1:]:
        pd.testing.assert_frame_equal(by_issue[0], other)


def test_winters_start_at_1982_and_every_row_has_an_aimag(training):
    assert training["winter"].min() == FIRST_WINTER_END_YEAR
    assert training["aimag"].notna().all()


def test_the_floor_drops_under_1_percent_of_soum_winters(processed_dir, training):
    without_floor = read_training_table(processed_dir, min_herd_su=0)

    dropped = 1 - soum_winters(training) / soum_winters(without_floor)

    # Measured: 54 of 14,398, about 0.4%.
    assert 0 < dropped < 0.01
