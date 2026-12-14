"""The training table, checked on tiny hand-made tables."""

import pandas as pd
import pytest

from manul_ml.availability import ISSUES, issue_date
from manul_ml.features import FEATURES, ID_COLUMNS
from manul_ml.training import LABELS, training_table

SOUMS = pd.DataFrame({"asid": [1, 2, 3], "aimag_en": ["Arkhangai", "Khovd", "Uvs"]})


def forecasts(*soum_winters: tuple[int, int]) -> pd.DataFrame:
    """Feature rows for each (asid, winter): one per issue, every feature 1.0."""
    table = pd.DataFrame(
        [
            {
                "asid": asid,
                "winter": winter,
                "issue": issue,
                "issue_date": pd.Timestamp(issue_date(winter, issue)),
            }
            for asid, winter in soum_winters
            for issue in ISSUES
        ]
    )
    return table.assign(**dict.fromkeys(FEATURES, 1.0))


def labels(*rows: tuple) -> pd.DataFrame:
    """Label rows, each (asid, winter, herd_start_su, dzud, dzud_deaths).

    A None label becomes <NA> and a None herd NaN, as in dzud_labels.parquet.
    """
    table = pd.DataFrame(
        rows, columns=["asid", "winter", "herd_start_su", "dzud", "dzud_deaths"]
    )
    return table.astype(
        {"herd_start_su": "float64", "dzud": "boolean", "dzud_deaths": "boolean"}
    )


def test_each_soum_winter_keeps_one_row_per_issue_with_its_labels_and_aimag():
    table = training_table(
        forecasts((1, 2010), (2, 2010)),
        labels(
            (1, 2010, 20_000, True, False),
            (2, 2010, 50_000, False, None),
            # No forecast for 1981, so this label adds no row.
            (1, 1981, 20_000, True, True),
        ),
        SOUMS,
    )

    assert table.columns.tolist() == [
        *ID_COLUMNS,
        "aimag",
        *FEATURES,
        "herd_start_su",
        *LABELS,
    ]
    expected = pd.DataFrame(
        {
            "asid": [1] * len(ISSUES) + [2] * len(ISSUES),
            "winter": 2010,
            "issue": [*ISSUES, *ISSUES],
            "aimag": ["Arkhangai"] * len(ISSUES) + ["Khovd"] * len(ISSUES),
            "dzud": pd.array(
                [True] * len(ISSUES) + [False] * len(ISSUES), dtype="boolean"
            ),
            "dzud_deaths": pd.array(
                [False] * len(ISSUES) + [None] * len(ISSUES), dtype="boolean"
            ),
        }
    )
    pd.testing.assert_frame_equal(table[expected.columns], expected)


def test_a_row_with_neither_label_known_is_dropped():
    table = training_table(
        forecasts((1, 2010), (1, 2011), (1, 2012)),
        labels(
            (1, 2010, 20_000, True, None),
            # Deaths only: the models can't learn from it, but it can be scored.
            (1, 2011, 20_000, None, False),
            (1, 2012, 20_000, None, None),
        ),
        SOUMS,
    )

    assert table["winter"].unique().tolist() == [2010, 2011]


def test_the_floor_keeps_exactly_10000_and_drops_9999_and_an_unknown_herd():
    table = training_table(
        forecasts((1, 2010), (2, 2010), (3, 2010)),
        labels(
            (1, 2010, 10_000, True, True),
            (2, 2010, 9_999, True, True),
            (3, 2010, None, True, True),
        ),
        SOUMS,
    )

    assert table["asid"].unique().tolist() == [1]


def test_min_herd_su_0_keeps_small_herds():
    table = training_table(
        forecasts((1, 2010), (2, 2010)),
        labels((1, 2010, 9_999, True, True), (2, 2010, 500, False, False)),
        SOUMS,
        min_herd_su=0,
    )

    assert table["asid"].unique().tolist() == [1, 2]


def test_a_soum_winter_labelled_twice_raises():
    twice = labels((1, 2010, 20_000, True, True), (1, 2010, 20_000, False, False))

    with pytest.raises(pd.errors.MergeError):
        training_table(forecasts((1, 2010)), twice, SOUMS)
