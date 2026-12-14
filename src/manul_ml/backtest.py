"""The backtest: every soum-winter gets a risk from a forecast that never saw it.

Each scheme holds out one group at a time, trains on the rest and predicts
the group:

- leave one winter out: could the forecast have seen this winter coming?
- leave one aimag out: does it work in a part of the country it never saw?

``uv run python -m manul_ml.backtest`` runs main(), which writes backtest_predictions.parquet in
data/processed and the report, reports/backtest.md.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from manul_ml import paths
from manul_ml.availability import ISSUES
from manul_ml.features import (
    DECEMBER_ONLY_FEATURES,
    FEATURES,
    JANUARY_ONLY_FEATURES,
)
from manul_ml.models import make_models
from manul_ml.report import write_report
from manul_ml.training import LABELS, read_training_table

# The column each scheme holds out by, and its name.
SCHEMES = {
    "winter": "leave one winter out",
    "walk_forward": "walk forward (2000-2025)",
    "aimag": "leave one aimag out",
}

WALK_FORWARD_FIRST_WINTER = 2000

# The label the models learn from. Net loss covers every winter since 1982,
# including the big dzuds of 2000-02 and 2010. Deaths start only in 2012.
TRAIN_LABEL = "dzud"


def features_for(issue: str) -> list[str]:
    """The features a forecast issued on ``issue`` can use.

    Features not yet available on ``issue`` are always NaN. Leaving them out up
    front keeps the imputer from dropping empty columns in every fold.
    """
    if issue == "nov":
        excluded = set(DECEMBER_ONLY_FEATURES) | set(JANUARY_ONLY_FEATURES)
        return [feature for feature in FEATURES if feature not in excluded]
    if issue == "dec":
        excluded = set(JANUARY_ONLY_FEATURES)
        return [feature for feature in FEATURES if feature not in excluded]
    return list(FEATURES)


def held_out_risk(
    table: pd.DataFrame,
    model: BaseEstimator,
    features: list[str],
    hold_out: str,
    label: str = TRAIN_LABEL,
) -> pd.Series:
    """Each row's risk from a copy of ``model`` that never saw the row's group.

    ``hold_out`` names the column to hold out by, such as "winter": each
    winter in turn is predicted by a copy trained on all the others.
    """
    X = table[["asid", *features]]
    risk = pd.Series(np.nan, index=table.index)
    for group in table[hold_out].unique():
        held_out = table[hold_out] == group
        # Train only on rows whose label is known. A row with only the deaths
        # label can't train, and astype(int) raises on <NA>. It is still
        # predicted below, so it can be scored on deaths.
        train = ~held_out & table[label].notna()
        # clone gives a fresh, untrained copy for each group, so nothing
        # learned for one group carries into the next, and the caller's
        # model stays untouched.
        fitted = clone(model).fit(X[train], table.loc[train, label].astype(int))
        risk[held_out] = fitted.predict_proba(X[held_out])[:, 1]
    return risk


def walk_forward_risk(
    table: pd.DataFrame,
    model: BaseEstimator,
    features: list[str],
    label: str = TRAIN_LABEL,
    first_winter: int = WALK_FORWARD_FIRST_WINTER,
) -> pd.Series:
    """Each winter's risk from a model trained strictly on earlier winters."""
    X = table[["asid", *features]]
    risk = pd.Series(np.nan, index=table.index)
    for winter in sorted(table["winter"].unique()):
        if winter < first_winter:
            continue
        held_out = table["winter"] == winter
        train = (table["winter"] < winter) & table[label].notna()
        if not train.any() or table.loc[train, label].nunique() < 2:
            continue
        fitted = clone(model).fit(X[train], table.loc[train, label].astype(int))
        risk[held_out] = fitted.predict_proba(X[held_out])[:, 1]
    return risk


def run_backtest(
    table: pd.DataFrame,
    schemes: Sequence[str] = tuple(SCHEMES),
    issues: Sequence[str] = ISSUES,
) -> pd.DataFrame:
    """One row per scheme, issue, model and soum-winter, with its held-out risk.

    Columns: scheme, issue, model, asid, winter, aimag, the labels and risk.
    One long table can be sliced any way with groupby; the report reads it.
    ``schemes`` and ``issues`` pick a slice, such as only leave one winter
    out in January.
    """
    parts = []
    for scheme in schemes:
        for issue in issues:
            # Each issue on its own: a November model trained on January rows
            # would learn from autumn snow it never gets. Pooled, each
            # soum-winter would also count twice.
            rows = table[table["issue"] == issue]
            features = features_for(issue)
            for name, model in make_models(features).items():
                if scheme == "walk_forward":
                    risk = walk_forward_risk(rows, model, features)
                    part = (
                        rows[["asid", "winter", "aimag", *LABELS]]
                        .assign(risk=risk)
                        .dropna(subset=["risk"])
                    )
                else:
                    part = rows[["asid", "winter", "aimag", *LABELS]].assign(
                        risk=held_out_risk(rows, model, features, scheme)
                    )
                part.insert(0, "scheme", scheme)
                part.insert(1, "issue", issue)
                part.insert(2, "model", name)
                parts.append(part)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    """Run the whole backtest, save its risks and write the report.

    The risks are saved so a notebook, and later the dashboard, can load them
    without rerunning. Git ignores Parquet files, so they stay on this machine.
    """
    predictions = run_backtest(read_training_table())
    predictions_path = paths.PROCESSED_DIR / "backtest_predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    print(predictions_path)
    # Only the slice the floor table shows: one of the four.
    no_floor = run_backtest(
        read_training_table(min_herd_su=0), schemes=["winter"], issues=["jan"]
    )
    print(write_report(predictions, no_floor))


# python -m manul_ml.backtest runs this file as a script. The guard keeps a
# plain import, from the tests or the notebook, from starting a full run.
if __name__ == "__main__":
    main()
