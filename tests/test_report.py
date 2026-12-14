"""The backtest report, checked on small made-up predictions."""

import numpy as np
import pandas as pd
import pytest

from manul_ml.availability import ISSUES
from manul_ml.backtest import SCHEMES
from manul_ml.report import (
    floor_table,
    knowing_severity,
    markdown_table,
    report_text,
    severity_table,
    winter_table,
    write_report,
)
from manul_ml.training import LABELS

MODELS = ["soum_rate", "drought_snow_rule", "logistic", "boosted_trees"]

HEADINGS = [
    "# Backtest",
    "## How to read this page",
    "## Headline: leave one winter out",
    "### Net loss of 10% or more (1982-2025)",
    "### Deaths of 6% or more (2012-2025)",
    "## How much of it is the winter?",
    "## Every score",
    "## Winter by winter",
    "## Calibration",
    "### logistic",
    "### boosted_trees",
    "## The herd floor",
]


def random_predictions(seed: int = 0) -> pd.DataFrame:
    """Random risks and labels for every scheme, issue and model: 20 soums x 3 winters."""
    rng = np.random.default_rng(seed)
    soum_winters = pd.DataFrame(
        [(asid, winter) for asid in range(1, 21) for winter in (2015, 2016, 2017)],
        columns=["asid", "winter"],
    )
    rows = len(soum_winters)
    soum_winters["aimag"] = "aimag " + (soum_winters["asid"] % 2).astype(str)
    for label in LABELS:
        soum_winters[label] = pd.array(rng.random(rows) < 0.3, dtype="boolean")
    parts = [
        soum_winters.assign(
            scheme=scheme, issue=issue, model=model, risk=rng.random(rows)
        )
        for scheme in SCHEMES
        for issue in ISSUES
        for model in MODELS
    ]
    return pd.concat(parts, ignore_index=True)


def test_markdown_table_rounds_and_leaves_nan_empty():
    table = pd.DataFrame(
        {"model": ["a", "b"], "auc": [0.12345, np.nan], "rows": [10, 20]}
    )

    assert markdown_table(table).splitlines() == [
        "| model | auc | rows |",
        "| --- | --- | --- |",
        "| a | 0.12 | 10 |",
        "| b |  | 20 |",
    ]
    assert markdown_table(table, digits=3).splitlines()[2] == "| a | 0.123 | 10 |"


def test_knowing_severity_sets_each_winters_mean_risk_to_its_dzud_share():
    # 2010 had 2 dzuds in 4 soums, 2011 none, yet 2011 got twice the risks.
    # The last row's label is unknown.
    rows = pd.DataFrame(
        {
            "winter": [2010] * 4 + [2011] * 5,
            "risk": [0.2, 0.1, 0.05, 0.05] + [0.4, 0.2, 0.1, 0.1, 0.9],
            "dzud": pd.array(
                [True, True, False, False] + [False] * 4 + [None], dtype="boolean"
            ),
        }
    )

    rescaled = knowing_severity(rows)

    assert len(rescaled) == 8
    means = rescaled.groupby("winter")["risk"].mean()
    assert means.tolist() == pytest.approx([0.5, 0.0])
    assert rescaled["risk"].iloc[:4].tolist() == pytest.approx([1.0, 0.5, 0.25, 0.25])


def test_the_report_has_every_section_and_the_counts(tmp_path):
    predictions = random_predictions()

    path = write_report(
        predictions, no_floor=predictions, path=tmp_path / "backtest.md"
    )

    lines = path.read_text(encoding="utf-8").splitlines()
    for heading in HEADINGS:
        assert heading in lines, heading
    assert any(
        "20 soums, 3 winters (2015-2017) and 60 soum-winters" in line for line in lines
    )


def test_knowing_severity_caps_a_risk_at_1():
    # The mean risk 0.125 must become 0.5, so 0.3 would become 1.2.
    rows = pd.DataFrame(
        {
            "winter": [2010] * 4,
            "risk": [0.3, 0.1, 0.05, 0.05],
            "dzud": [True, True, False, False],
        }
    )

    assert knowing_severity(rows)["risk"].tolist() == pytest.approx([1, 0.4, 0.2, 0.2])


def test_knowing_the_severity_fixes_a_forecast_that_misjudged_the_winters():
    # Within each winter the dzuds got the highest risks, but 2010 got the high
    # risks and 2011 had the dzuds. Only 7 of the 16 dzud-calm pairs are in
    # the right order. Rescaled to each winter's dzud share, all 16 are.
    predictions = pd.DataFrame(
        {
            "scheme": "winter",
            "issue": "jan",
            "model": "logistic",
            "winter": [2010] * 4 + [2011] * 4,
            "risk": [0.9, 0.8, 0.7, 0.6] + [0.4, 0.3, 0.2, 0.05],
            "dzud": [True, False, False, False] + [True, True, True, False],
        }
    )

    table = severity_table(predictions)

    assert table["auc"].tolist() == pytest.approx([7 / 16])
    assert table["auc_knowing_severity"].tolist() == [1]


def january_aucs(text: str, heading: str) -> list[str]:
    """The auc cells of the January rows in the table under ``heading``."""
    table = text[text.index(heading) :].split("\n\n")[1]
    rows = [line.strip("| ").split(" | ") for line in table.splitlines()]
    return [row[4] for row in rows if row[0] == "jan"]


def test_the_tables_read_leave_one_winter_out_in_january():
    # Perfect risks in that slice and perfectly wrong ones everywhere else, so
    # a table that reads the wrong slice shows an auc of 0 instead of 1.
    predictions = random_predictions()
    dzud = predictions["dzud"].astype(float)
    in_slice = (predictions["scheme"] == "winter") & (predictions["issue"] == "jan")
    predictions["risk"] = dzud.where(in_slice, 1 - dzud)
    # Deaths are the opposite of net loss, so the deaths table shows 0.
    predictions["dzud_deaths"] = ~predictions["dzud"]
    no_floor = predictions.assign(risk=1 - predictions["risk"])

    assert (severity_table(predictions)["auc"] == 1).all()
    by_winter = winter_table(predictions)
    assert (by_winter[["logistic auc", "boosted_trees auc"]] == 1).all(axis=None)
    assert floor_table(predictions, no_floor)["auc"].tolist() == [1] * 4 + [0] * 4
    text = report_text(predictions)
    assert january_aucs(text, "### Net loss") == ["1.000"] * len(MODELS)
    assert january_aucs(text, "### Deaths") == ["0.000"] * len(MODELS)
