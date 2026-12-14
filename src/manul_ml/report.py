"""The backtest report: one page, reports/backtest.md, written from the predictions.

Numbers typed by hand drift from the code. Written by code, the page always
matches the last run, and git shows how it changed.
"""

from pathlib import Path

import pandas as pd

from manul_ml import paths
from manul_ml.scores import calibration, known_rows, score, scores_by_winter
from manul_ml.training import LABELS, MIN_HERD_SU

# The headline and the detail tables use one slice: leave one winter out,
# 1 January forecasts. The baselines are left out of the detail tables,
# because their winter-by-winter numbers are noise.
HEADLINE_SCHEME = "winter"
DETAIL_ISSUE = "jan"
DETAIL_MODELS = ("logistic", "boosted_trees")

LABEL_NAMES = {
    "dzud": "net loss of 10% or more (1982-2025)",
    "dzud_deaths": "deaths of 6% or more (2012-2025)",
}

# The page's prose. Kept here so report_text stays short.
HOW_TO_READ = """\
Every risk on this page comes from a forecast that never saw the soum-winter it
predicts: that winter (or, in the aimag scheme, that aimag) was held out of its
training.

- **rows**: the soum-winters whose label is known.
- **auc**: take a random dzud soum-winter and a random calm one. auc is how
  often the dzud one got the higher risk. 0.5 is a coin toss, 1 is perfect.
- **brier**: the mean of (risk - outcome) squared, with a dzud as 1 and calm as
  0. It checks that the risks are the right size. Lower is better.
- **caught_top20**: if aid each winter goes to the 1 in 5 soums with the
  highest risk, the share of all real dzuds it reaches. Random aid reaches
  about 0.20. The best possible is below 1, because in big dzuds more soums are
  hit than aid can cover.

soum_rate can score below 0.5. Holding out a winter removes that winter's dzuds
from each soum's count, so it predicts a little lower in exactly the winters
that had dzuds."""

SEVERITY_NOTE = """\
How much of the auc comes from knowing how bad each winter was? Here each
forecast's risks are rescaled so that every winter's mean risk equals that
winter's real dzud share. The order within each winter stays the same, so the
gap between the two columns is the part of the error that is about the winter
itself, which no forecast here knows in advance."""

SCHEMES_NOTE = """\
In the aimag scheme, each aimag is predicted by a forecast trained on the other
aimags, but on the same winters. It sees how bad each winter was next door, so
it scores too high. Leave one winter out tests all 44 winters; walk_forward
tests 2000-2025 training strictly on earlier winters."""

# The tables after the headline all show this one slice.
SLICE_NOTE = "Leave one winter out, 1 January forecasts, scored on net loss."

FLOOR_NOTE = f"""\
Soum-winters whose herd before the winter was under {MIN_HERD_SU:,} sheep units
are left out of training and scoring (training.MIN_HERD_SU). This compares the
scores with and without that floor."""


def cell(value: object, digits: int) -> str:
    """One table cell: empty for a missing value, a float rounded to ``digits``."""
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(table: pd.DataFrame, digits: int = 2) -> str:
    """``table`` as a Markdown table: a header row, a divider, one line per row.

    Written by hand because pandas' to_markdown needs the tabulate package.
    """
    lines = [
        "| " + " | ".join(str(column) for column in table.columns) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
    ]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value, digits) for value in row) + " |")
    return "\n".join(lines)


def one_slice(
    predictions: pd.DataFrame,
    scheme: str = HEADLINE_SCHEME,
    issue: str = DETAIL_ISSUE,
    model: str | None = None,
) -> pd.DataFrame:
    """The rows of one scheme and issue, and of one model if given."""
    rows = (predictions["scheme"] == scheme) & (predictions["issue"] == issue)
    if model is not None:
        rows &= predictions["model"] == model
    return predictions[rows]


def all_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """Every score: one row per scheme, issue, model and label.

    sort=False keeps the order the backtest ran in.
    """
    rows = []
    for (scheme, issue, model), part in predictions.groupby(
        ["scheme", "issue", "model"], sort=False
    ):
        for label in LABELS:
            keys = {"scheme": scheme, "issue": issue, "model": model, "label": label}
            rows.append(keys | score(part, label))
    return pd.DataFrame(rows)


def knowing_severity(rows: pd.DataFrame, label: str = "dzud") -> pd.DataFrame:
    """The known rows, with risks rescaled as if each winter's severity were known.

    Each risk is multiplied by its winter's real dzud share over its winter's
    mean risk, so each winter's mean risk becomes its dzud share. The order
    within each winter stays the same. A risk scaled past 1 is capped at 1,
    because the Brier score refuses it; the ties this makes move the auc by
    at most 0.0001.
    """
    known = known_rows(rows, label)
    by_winter = known.groupby("winter")
    dzud_share = by_winter[label].transform("mean")
    mean_risk = by_winter["risk"].transform("mean")
    return known.assign(risk=(known["risk"] * dzud_share / mean_risk).clip(upper=1))


def severity_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Each model's auc as forecast, and once it knows each winter's severity."""
    rows = []
    for model, part in one_slice(predictions).groupby("model", sort=False):
        rows.append(
            {
                "model": model,
                "auc": score(part, "dzud")["auc"],
                "auc_knowing_severity": score(knowing_severity(part), "dzud")["auc"],
            }
        )
    return pd.DataFrame(rows)


def winter_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per winter: its soums and dzud share, then each detail model's scores."""
    parts = []
    for model in DETAIL_MODELS:
        by_winter = scores_by_winter(one_slice(predictions, model=model), "dzud")
        by_winter = by_winter.set_index("winter")
        # soums and dzud_share are the same for every model, so keep them once.
        if not parts:
            parts.append(by_winter[["soums", "dzud_share"]])
        detail = by_winter[["mean_risk", "auc", "caught_top20"]]
        parts.append(detail.add_prefix(f"{model} "))
    return pd.concat(parts, axis=1).reset_index()


def floor_table(predictions: pd.DataFrame, no_floor: pd.DataFrame) -> pd.DataFrame:
    """Each model's headline scores, with the herd floor and without it."""
    rows = []
    for floor, run in ((f"{MIN_HERD_SU:,} SU", predictions), ("none", no_floor)):
        for model, part in one_slice(run).groupby("model", sort=False):
            rows.append({"floor": floor, "model": model} | score(part, "dzud"))
    return pd.DataFrame(rows)


def report_text(predictions: pd.DataFrame, no_floor: pd.DataFrame | None = None) -> str:
    """The whole report as Markdown, from run_backtest's predictions.

    ``no_floor`` is a backtest run without the herd floor. When given, the
    report ends with a comparison.
    """
    logistic = one_slice(predictions, model="logistic")
    soums = logistic["asid"].nunique()
    winters = logistic["winter"]
    counts = (
        f"Leave one winter out, 1 January forecasts: {soums} soums,"
        f" {winters.nunique()} winters ({winters.min()}-{winters.max()})"
        f" and {len(logistic):,} soum-winters."
    )
    sections = [
        "# Backtest",
        "Written by `uv run python -m manul_ml.backtest` from the last run. Don't edit by hand.",
        counts,
        "## How to read this page",
        HOW_TO_READ,
        # Written out, not read from backtest.SCHEMES: backtest imports this
        # module to write the report, and two modules can't import each other.
        "## Headline: leave one winter out",
    ]
    scores = all_scores(predictions)
    headline = scores[scores["scheme"] == HEADLINE_SCHEME]
    columns = ["issue", "model", "rows", "dzud_share", "auc", "brier", "caught_top20"]
    for label in LABELS:
        sections.append(f"### {LABEL_NAMES[label].capitalize()}")
        sections.append(
            markdown_table(headline[headline["label"] == label][columns], 3)
        )
    walk_forward = scores[scores["scheme"] == "walk_forward"]
    if not walk_forward.empty:
        sections.append("## Walk-forward (2000-2025)")
        for label in LABELS:
            sections.append(f"### {LABEL_NAMES[label].capitalize()}")
            sections.append(
                markdown_table(walk_forward[walk_forward["label"] == label][columns], 3)
            )
    sections += [
        "## How much of it is the winter?",
        SEVERITY_NOTE,
        SLICE_NOTE,
        markdown_table(severity_table(predictions), 3),
        "## Every score",
        SCHEMES_NOTE,
        markdown_table(scores, 3),
        "## Winter by winter",
        SLICE_NOTE + " auc and caught_top20 are empty in a winter with no dzud.",
        markdown_table(winter_table(predictions)),
        "## Calibration",
        SLICE_NOTE + " Soums grouped by risk. If the risks are the right size,"
        " mean_risk is close to dzud_share in every row.",
    ]
    for model in DETAIL_MODELS:
        bins = calibration(one_slice(predictions, model=model), "dzud")
        # Each bin as text, such as (0.05, 0.1].
        bins = bins.reset_index(names="risk").astype({"risk": str})
        sections += [f"### {model}", markdown_table(bins, 3)]
    if no_floor is not None:
        sections += [
            "## The herd floor",
            FLOOR_NOTE,
            SLICE_NOTE,
            markdown_table(floor_table(predictions, no_floor), 3),
        ]
    return "\n\n".join(sections) + "\n"


def write_report(
    predictions: pd.DataFrame,
    no_floor: pd.DataFrame | None = None,
    path: Path | None = None,
) -> Path:
    """Write report_text to ``path`` (default reports/backtest.md) and return it."""
    path = Path(path) if path is not None else paths.REPORTS_DIR / "backtest.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text(predictions, no_floor), encoding="utf-8")
    return path
