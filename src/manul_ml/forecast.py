"""The model Manul ships: one per issue, trained once on every labelled winter.

The backtest trained throwaway copies only to score the method, and kept
none of them. The models here are the ones the forecast uses.

``uv run python -m manul_ml.forecast train`` saves both models in data/models and writes their
weights to reports/forecast_weights.md.

``uv run python -m manul_ml.forecast predict --winter 2024 --issue jan`` writes every soum's risk
for that winter to data/processed/risk_by_soum_2024_jan.parquet.
"""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from manul_ml import paths
from manul_ml.availability import ISSUES
from manul_ml.backtest import TRAIN_LABEL, features_for
from manul_ml.models import logistic_model
from manul_ml.report import markdown_table
from manul_ml.scores import TOP_SHARE
from manul_ml.training import read_training_table

# predict refuses when a number input is missing for more than this share of
# the soums. Normal gaps are under 6%, and the median fill handles those; a
# whole input missing would be filled with the training median everywhere.
MAX_MISSING_SHARE = 0.5

# How many reasons each risk row names.
REASONS = 3

# The weights page's prose. Kept here so weights_text stays short.
HOW_TO_READ = """\
The forecast is a logistic regression: it multiplies each input by its weight,
adds them up and turns the sum into a risk.

- **weight**: positive raises the risk, negative lowers it. The table is
  sorted by size, biggest first, either sign.
- **odds_multiplier**: e to the power of the weight. For a number, it is what
  one standard deviation more does to the odds of a dzud: 2.0 doubles them,
  0.5 halves them. The numbers are scaled to a standard deviation of 1 before
  they are weighed, so their weights can be compared with each other."""

READ_WITH_CARE = """\
- **Zones** are 1 for the soum's zone and 0 for the others, not scaled. All
  five have a weight, so they are compared with each other, not with "no
  zone". To compare two zones, take the difference of their weights. Static
  zones are excluded from each soum's top three reasons so explanations focus
  on seasonal drivers."""


def training_rows(
    table: pd.DataFrame, issue: str, last_winter: int | None = None
) -> pd.DataFrame:
    """The rows a model for ``issue`` learns from: that issue, label known.

    ``last_winter`` keeps only the winters up to and including it, to replay
    a past winter as if its outcome were not known yet.
    """
    # Some rows have only the deaths label. train_final's astype(int) would
    # raise on the missing dzud label, as in held_out_risk.
    keep = (table["issue"] == issue) & table[TRAIN_LABEL].notna()
    if last_winter is not None:
        keep &= table["winter"] <= last_winter
    return table[keep]


def train_final(rows: pd.DataFrame, issue: str) -> Pipeline:
    """The logistic regression for ``issue``, trained on ``rows``.

    The features and the pipeline come from the backtest's own code, so this
    is the model the backtest scored, not a look-alike.
    """
    features = features_for(issue)
    model = logistic_model(features)
    # asid goes in as in the backtest; the pipeline drops it. fit returns
    # the model itself.
    return model.fit(rows[["asid", *features]], rows[TRAIN_LABEL].astype(int))


def metadata(rows: pd.DataFrame, issue: str) -> dict:
    """How a model was made: what it learned from, and with which scikit-learn."""
    return {
        "issue": issue,
        "label": TRAIN_LABEL,
        "features": features_for(issue),
        # int(...) and float(...): pandas gives numpy numbers. json.dumps refuses
        # numpy integers, and plain Python types keep the dict simple to reuse.
        "first_winter": int(rows["winter"].min()),
        "last_winter": int(rows["winter"].max()),
        "rows": len(rows),
        "dzud_share": round(float(rows[TRAIN_LABEL].mean()), 4),
        "sklearn": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def model_paths(issue: str, models_dir: Path | None = None) -> tuple[Path, Path]:
    """The model file for ``issue`` and the JSON file next to it.

    save_model and load_model both get their names here, so they always
    agree. ``models_dir`` defaults to ``paths.MODELS_DIR``; tests pass a
    temporary folder instead.
    """
    models_dir = Path(models_dir) if models_dir is not None else paths.MODELS_DIR
    model_path = models_dir / f"logistic_{issue}.joblib"
    return model_path, model_path.with_suffix(".json")


def save_model(
    model: Pipeline, meta: dict, models_dir: Path | None = None
) -> list[Path]:
    """Write the model and its metadata, and return both paths."""
    model_path, meta_path = model_paths(meta["issue"], models_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return [model_path, meta_path]


class ModelVersionError(RuntimeError):
    """A saved model was made with another scikit-learn than the one installed."""


def load_model(issue: str, models_dir: Path | None = None) -> Pipeline:
    """The saved model for ``issue``, after checking its scikit-learn version.

    The check comes before unpickling: scikit-learn doesn't promise that a
    model saved by another version works the same.
    """
    model_path, meta_path = model_paths(issue, models_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Run uv run python -m manul_ml.forecast train."
        )
    meta = json.loads(meta_path.read_text())
    if meta["sklearn"] != sklearn.__version__:
        raise ModelVersionError(
            f"{model_path} was made with scikit-learn {meta['sklearn']}, but "
            f"{sklearn.__version__} is installed. Run uv run python -m manul_ml.forecast train."
        )
    return joblib.load(model_path)


def readable(name: str) -> str:
    """A pipeline column name as a person would say it.

    numbers__x is x, log__x is "log x", zone__zone_Desert zone is
    "zone: Desert zone", and a missingindicator_ column gets " missing".
    """
    # The part before __ is the ColumnTransformer step that made the column.
    step, column = name.split("__", 1)
    missing = column.startswith("missingindicator_")
    # removeprefix, not replace: only the start of the name may change.
    column = column.removeprefix("missingindicator_")
    if step == "log":
        column = f"log {column}"
    elif step == "zone":
        column = f"zone: {column.removeprefix('zone_')}"
    return f"{column} missing" if missing else column


def weights(model: Pipeline) -> pd.DataFrame:
    """Every input's weight by name, the biggest first, either sign."""
    weight = model[-1].coef_[0]
    table = pd.DataFrame(
        {
            "input": [readable(name) for name in model[:-1].get_feature_names_out()],
            "weight": weight,
            "odds_multiplier": np.exp(weight),
        }
    )
    # key=abs sorts by size: a strong negative weight, such as rain, matters
    # as much as a strong positive one. kind="stable" keeps any tied weights in
    # the pipeline's order across platforms.
    table = table.sort_values("weight", key=abs, ascending=False, kind="stable")
    return table.reset_index(drop=True)


def weights_text(models: dict[str, tuple[Pipeline, dict]]) -> str:
    """The weights page as Markdown. ``models`` maps each issue to (model, meta)."""
    sections = [
        "# Forecast weights",
        "Written by `uv run python -m manul_ml.forecast train`. Don't edit by hand.",
        "## How to read this page",
        HOW_TO_READ,
        "### Read with care",
        READ_WITH_CARE,
    ]
    for issue, (model, meta) in models.items():
        trained_on = (
            f"Trained on {meta['rows']:,} soum-winters, "
            f"{meta['first_winter']}-{meta['last_winter']}, "
            f"{meta['dzud_share']:.1%} of them dzuds."
        )
        sections += [
            f"## Issued {issue}",
            trained_on,
            markdown_table(weights(model), digits=2),
        ]
    return "\n\n".join(sections) + "\n"


def train(
    table: pd.DataFrame,
    models_dir: Path | None = None,
    report_path: Path | None = None,
) -> list[Path]:
    """Train and save a model per issue, write the weights page, return the paths.

    ``report_path`` defaults to reports/forecast_weights.md.
    """
    report_path = (
        Path(report_path)
        if report_path is not None
        else paths.REPORTS_DIR / "forecast_weights.md"
    )
    written = []
    models = {}
    for issue in ISSUES:
        rows = training_rows(table, issue)
        model = train_final(rows, issue)
        meta = metadata(rows, issue)
        written += save_model(model, meta, models_dir)
        models[issue] = (model, meta)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(weights_text(models), encoding="utf-8")
    return [*written, report_path]


def contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Each input's share of each row's log-odds: its weight times its scaled value.

    The shares plus the intercept add up to the log-odds exactly. A number at
    its training mean scales to 0 and adds 0, so each share reads as "compared
    with an average soum-winter". Zones aren't scaled: a zone adds its full
    weight wherever it applies.
    """
    # Every step but the regression: the columns the regression sees.
    scaled = model[:-1].transform(X)
    names = [readable(name) for name in model[:-1].get_feature_names_out()]
    # Broadcasting multiplies each column by its own weight.
    return pd.DataFrame(scaled * model[-1].coef_[0], columns=names, index=X.index)


def top_reasons(added: pd.DataFrame, count: int = REASONS) -> pd.Series:
    """The names of the ``count`` seasonal inputs that raise each row's risk most.

    Missing flags and static ecological zones are left out: "Desert zone"
    doesn't change from winter to winter and isn't an actionable driver.
    """
    kept = added[
        [
            name
            for name in added.columns
            if not name.endswith(" missing") and not name.startswith("zone: ")
        ]
    ]

    def reasons(row: pd.Series) -> str:
        raising = row[row > 0].sort_values(ascending=False, kind="stable")
        return ", ".join(raising.index[:count])

    return kept.apply(reasons, axis=1)


class MissingInputsError(ValueError):
    """The feature table can't honestly forecast this winter and issue."""


def calibrate_to_outlook(risk: pd.Series, target_mean: float) -> pd.Series:
    """Shift every soum's log-odds by one constant so the mean risk equals ``target_mean``.

    Keeps the exact ranking order of soums and keeps every probability in (0, 1).
    Lets the forecast incorporate an external winter-severity outlook (such as
    NAMEM's published share of high-risk territory) without changing the model.
    """
    if not 0 < target_mean < 1:
        raise ValueError(f"target_mean must be between 0 and 1, got {target_mean}")
    p = np.clip(risk.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    log_odds = np.log(p / (1 - p))
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        shifted = 1 / (1 + np.exp(-(log_odds + mid)))
        if shifted.mean() < target_mean:
            lo = mid
        else:
            hi = mid
    calibrated = 1 / (1 + np.exp(-(log_odds + (lo + hi) / 2)))
    return pd.Series(calibrated, index=risk.index)


def risk_rows(
    model: Pipeline,
    feature_table: pd.DataFrame,
    winter: int,
    issue: str,
    outlook: float | None = None,
) -> pd.DataFrame:
    """Every soum's risk for one winter and issue, ranked, the top fifth flagged.

    Raises MissingInputsError if the table has no rows for them, or if a
    number input is missing for more than MAX_MISSING_SHARE of the soums.
    """
    rows = feature_table[
        (feature_table["winter"] == winter) & (feature_table["issue"] == issue)
    ]
    if rows.empty:
        raise MissingInputsError(f"no features for winter {winter}, issue {issue}")
    features = features_for(issue)
    numbers = [feature for feature in features if feature != "zone"]
    # The mean of True/False is the share of True: the share missing.
    missing_share = rows[numbers].isna().mean()
    too_many = missing_share[missing_share > MAX_MISSING_SHARE]
    if not too_many.empty:
        named = ", ".join(f"{name} ({share:.0%})" for name, share in too_many.items())
        raise MissingInputsError(
            f"winter {winter}, issue {issue}: too many soums missing {named}"
        )
    X = rows[["asid", *features]]
    # Both are indexed like rows, so they line up before the sort below.
    raw_risk = pd.Series(model.predict_proba(X)[:, 1], index=rows.index)
    ranked = rows[["asid", "winter", "issue", "issue_date"]].assign(
        risk=calibrate_to_outlook(raw_risk, outlook)
        if outlook is not None
        else raw_risk,
        top_reasons=top_reasons(contributions(model, X)),
    )
    # asid breaks ties, so equal risks always come out in the same order.
    ranked = ranked.sort_values(["risk", "asid"], ascending=[False, True])
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    # The same fifth the backtest's caught_top20 scored, rounded up the same way.
    ranked["top_fifth"] = ranked["rank"] <= math.ceil(TOP_SHARE * len(ranked))
    return ranked.reset_index(drop=True)


def predict(
    winter: int,
    issue: str,
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
    outlook: float | None = None,
) -> Path:
    """Write risk_by_soum_{winter}_{issue}.parquet next to features.parquet."""
    processed_dir = (
        Path(processed_dir) if processed_dir is not None else paths.PROCESSED_DIR
    )
    features_path = processed_dir / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Run uv run python -m manul_ml.data features."
        )
    model = load_model(issue, models_dir)
    ranked = risk_rows(
        model, pd.read_parquet(features_path), winter, issue, outlook=outlook
    )
    risk_path = processed_dir / f"risk_by_soum_{winter}_{issue}.parquet"
    ranked.to_parquet(risk_path, index=False)
    return risk_path


def main(argv: list[str] | None = None) -> None:
    """Parse the command and run it. ``argv`` is for tests; None reads sys.argv."""
    parser = argparse.ArgumentParser(
        prog="uv run python -m manul_ml.forecast",
        description="Train Manul's forecast models and write each soum's risk.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "train", help="save all models in data/models and write their weights page"
    )
    predict_parser = commands.add_parser(
        "predict", help="write every soum's risk for one winter and issue"
    )
    predict_parser.add_argument(
        "--winter", type=int, required=True, help="the year the winter ends, e.g. 2024"
    )
    predict_parser.add_argument("--issue", choices=ISSUES, required=True)
    predict_parser.add_argument(
        "--outlook",
        type=float,
        default=None,
        help="optional national dzud share from an external outlook (e.g. 0.26)",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            written = train(read_training_table())
        else:  # "predict"; argparse has already rejected any other command
            written = [predict(args.winter, args.issue, outlook=args.outlook)]
    except (FileNotFoundError, ModelVersionError, ValueError) as err:
        # One clear line for a mistake the user can fix, not a traceback.
        parser.exit(1, f"error: {err}\n")
    for path in written:
        print(path)


# python -m manul_ml.forecast runs this file as a script. The guard keeps a
# plain import, from the tests or the notebook, from training anything.
if __name__ == "__main__":
    main()
