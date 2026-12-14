"""Replay a past winter: forecast it with a model that only knew the winters before.

``uv run python -m manul_ml.replay --winter 2024`` trains on winters up to 2023, forecasts every
soum's risk for winter 2023-24, and sets it beside what really happened. It
writes replay_2024_nov.parquet and replay_2024_jan.parquet in
data/processed, for the dashboard's replay mode, and the page
reports/replay_2024.md.

It lives apart from forecast.py: forecast is the product, and the replay is
an evaluation built on it. A replay command inside forecast.main would make
each module import the other.
"""

import argparse

import pandas as pd

from manul_ml import paths
from manul_ml.availability import ISSUES
from manul_ml.forecast import MissingInputsError, risk_rows, train_final, training_rows
from manul_ml.report import markdown_table
from manul_ml.scores import score
from manul_ml.training import LABELS, read_training_table

# The columns taken from dzud_labels.parquet: net loss and the NSO's deaths,
# each as a share and as a dzud label.
OUTCOMES = ["loss", "dzud", "deaths_share", "dzud_deaths"]


def replay(
    table: pd.DataFrame,
    feature_table: pd.DataFrame,
    labels: pd.DataFrame,
    winter: int,
    issue: str,
) -> pd.DataFrame:
    """Every soum's risk for ``winter``, with what really happened beside it.

    The model trains only on the winters up to ``winter - 1``.
    """
    # On 1 January 2024 the last known outcome was winter 2023. Training on
    # 2024 itself is the in-sample number from 6.4, and flatters the replay.
    model = train_final(training_rows(table, issue, last_winter=winter - 1), issue)
    ranked = risk_rows(model, feature_table, winter, issue)
    # how="left": a soum with no label still has a risk to show on the map.
    return ranked.merge(
        labels[["asid", "winter", *OUTCOMES]],
        on=["asid", "winter"],
        how="left",
        validate="one_to_one",
    )


def replay_scores(replayed: pd.DataFrame) -> pd.DataFrame:
    """One row of scores per label, from scores.score.

    A label with no known value is left out: deaths start in 2012, so a 2010
    replay has none, and roc_auc_score raises on zero rows.
    """
    rows = [
        {"label": label, **score(replayed, label)}
        for label in LABELS
        if replayed[label].notna().any()
    ]
    return pd.DataFrame(rows)


def flagged_vs_rest(replayed: pd.DataFrame) -> pd.DataFrame:
    """Two rows, the flagged fifth and the rest: how each group fared."""
    group = replayed["top_fifth"].map({True: "flagged fifth", False: "the rest"})
    return (
        replayed.groupby(group.rename("group"))
        .agg(
            soums=("asid", "size"),
            mean_risk=("risk", "mean"),
            dzud_share=("dzud", "mean"),
            mean_deaths=("deaths_share", "mean"),
        )
        .reset_index()
    )


def by_aimag(replayed: pd.DataFrame, soums: pd.DataFrame) -> pd.DataFrame:
    """One row per aimag, worst deaths first: where it hit, and did we flag it.

    Before 2012 there are no deaths, so the dzud share breaks the ties: all
    NaN, deaths alone would leave the aimags in alphabetical order.
    """
    with_aimag = replayed.merge(
        soums[["asid", "aimag_en"]], on="asid", how="left", validate="one_to_one"
    )
    return (
        with_aimag.groupby("aimag_en")
        .agg(
            soums=("asid", "size"),
            mean_risk=("risk", "mean"),
            flagged=("top_fifth", "sum"),
            dzud_share=("dzud", "mean"),
            mean_deaths=("deaths_share", "mean"),
        )
        .sort_values(["mean_deaths", "dzud_share"], ascending=False)
        .reset_index()
        .rename(columns={"aimag_en": "aimag"})
    )


def replay_text(
    replays: dict[str, pd.DataFrame], soums: pd.DataFrame, winter: int
) -> str:
    """The replay page as Markdown. ``replays`` maps each issue to replay's rows."""
    trained_on = (
        f"Each forecast comes from a model trained only on winters up to "
        f"{winter - 1}, as it could have been on the day it was issued."
    )
    sections = [
        f"# Replay of winter {winter - 1}-{winter % 100:02d}",
        "Written by `uv run python -m manul_ml.replay`. Don't edit by hand.",
        trained_on,
    ]
    for issue, replayed in replays.items():
        sections += [
            f"## Issued {issue}",
            "### Scores",
            markdown_table(replay_scores(replayed), digits=3),
            "### The flagged fifth and the rest",
            markdown_table(flagged_vs_rest(replayed), digits=3),
            "### By aimag, worst hit first",
            markdown_table(by_aimag(replayed, soums), digits=3),
        ]
    return "\n\n".join(sections) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Parse the command and run it. ``argv`` is for tests; None reads sys.argv."""
    parser = argparse.ArgumentParser(
        prog="uv run python -m manul_ml.replay",
        description="Replay a past winter with models that only knew the winters before.",
    )
    parser.add_argument(
        "--winter", type=int, default=2024, help="the year the winter ends (2024)"
    )
    args = parser.parse_args(argv)

    try:
        # read_training_table checks that all three files exist first.
        table = read_training_table()
        feature_table = pd.read_parquet(paths.PROCESSED_DIR / "features.parquet")
        labels = pd.read_parquet(paths.PROCESSED_DIR / "dzud_labels.parquet")
        soums = pd.read_parquet(
            paths.PROCESSED_DIR / "soums.geoparquet", columns=["asid", "aimag_en"]
        )
        replays = {
            issue: replay(table, feature_table, labels, args.winter, issue)
            for issue in ISSUES
        }
    except (FileNotFoundError, MissingInputsError) as err:
        # One clear line for a mistake the user can fix, not a traceback.
        parser.exit(1, f"error: {err}\n")

    written = []
    for issue, replayed in replays.items():
        path = paths.PROCESSED_DIR / f"replay_{args.winter}_{issue}.parquet"
        replayed.to_parquet(path, index=False)
        written.append(path)
    page_path = paths.REPORTS_DIR / f"replay_{args.winter}.md"
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(replay_text(replays, soums, args.winter), encoding="utf-8")
    written.append(page_path)
    for path in written:
        print(path)


# python -m manul_ml.replay runs this file as a script. The guard keeps a
# plain import, from the tests or the notebook, from replaying anything.
if __name__ == "__main__":
    main()
