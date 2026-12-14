"""The rows the models learn from and are scored on: each forecast with what its winter did.

The backtest, the report and the live model all read this one table, so they
can't quietly disagree about which soum-winters count.
"""

from pathlib import Path

import pandas as pd

from manul_ml import paths
from manul_ml.features import FEATURES, ID_COLUMNS

# Soum-winters whose herd at the December census before the winter is smaller
# than this, in sheep units, are left out. A herder household keeps about 590
# sheep units (592 in December 2025, by the NSO's census and household
# counts), and 6% of 10,000 is 600. So below this floor one household's
# losses can decide the label.
MIN_HERD_SU = 10_000

# The two dzud labels from dzud_labels.parquet: net herd loss and deaths; see
# labels.py. The models learn from the first. The backtest scores both.
LABELS = ("dzud", "dzud_deaths")


def training_table(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    soums: pd.DataFrame,
    min_herd_su: float = MIN_HERD_SU,
) -> pd.DataFrame:
    """One row per soum, winter and forecast issue, with its features and labels.

    Takes the feature table (``features.feature_table``), the label table
    (dzud_labels.parquet) and a soum table with ``asid`` and ``aimag_en``.
    Keeps the rows with at least one known label and a starting herd of at
    least ``min_herd_su`` sheep units.

    Columns: ``ID_COLUMNS``, ``aimag``, ``FEATURES``, ``herd_start_su``, then
    ``LABELS``.
    """
    # Each soum-winter has two feature rows, one per issue, but must have only
    # one label row. validate="many_to_one" raises MergeError if a soum-winter
    # is labelled twice, instead of quietly doubling its rows. "inner" drops
    # the label rows with no forecast: the winters before 1982.
    table = features.merge(
        labels[["asid", "winter", "herd_start_su", *LABELS]],
        on=["asid", "winter"],
        how="inner",
        validate="many_to_one",
    )
    # The aimag lets the backtest hold out a whole aimag at a time.
    aimags = soums[["asid", "aimag_en"]].rename(columns={"aimag_en": "aimag"})
    table = table.merge(aimags, on="asid", how="left", validate="many_to_one")

    # any, not all: a row with only the deaths label can't train, because the
    # models learn net loss, but the backtest can still score it.
    has_a_label = table[list(LABELS)].notna().any(axis=1)
    # NaN >= 10_000 is False, so a soum-winter whose starting herd is unknown
    # is dropped too.
    big_enough = table["herd_start_su"] >= min_herd_su
    table = table[has_a_label & big_enough]

    columns = [*ID_COLUMNS, "aimag", *FEATURES, "herd_start_su", *LABELS]
    return table[columns].reset_index(drop=True)


def read_training_table(
    processed_dir: Path | None = None, min_herd_su: float = MIN_HERD_SU
) -> pd.DataFrame:
    """Read the processed tables and return ``training_table`` of them.

    Reads soums.geoparquet, dzud_labels.parquet and features.parquet from
    ``processed_dir`` (default ``paths.PROCESSED_DIR``). If one is missing,
    raises FileNotFoundError naming the command that makes it.
    """
    processed_dir = (
        Path(processed_dir) if processed_dir is not None else paths.PROCESSED_DIR
    )
    # In the order the commands run, so with nothing built yet the error
    # names the first one: uv run python -m manul_ml.data build.
    commands = {
        "soums.geoparquet": "uv run python -m manul_ml.data build",
        "dzud_labels.parquet": "uv run python -m manul_ml.data labels",
        "features.parquet": "uv run python -m manul_ml.data features",
    }
    for name, command in commands.items():
        path = processed_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run {command}.")

    features = pd.read_parquet(processed_dir / "features.parquet")
    labels = pd.read_parquet(processed_dir / "dzud_labels.parquet")
    # Plain pandas reads two columns and skips the outlines, which we don't
    # need and which take most of the file.
    soums = pd.read_parquet(
        processed_dir / "soums.geoparquet", columns=["asid", "aimag_en"]
    )
    return training_table(features, labels, soums, min_herd_su)
