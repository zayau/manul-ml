"""Scores for a set of held-out risks: how well they rank, size and target dzuds.

Each function takes a predictions table with ``winter``, ``risk`` and a
label column such as ``dzud``, and leaves out the rows whose label is
missing. The table holds one forecast per soum-winter, so the November and
January forecasts are scored separately.

- AUC: does the forecast rank dzud soum-winters above calm ones? 0.5 is a
  coin toss, 1 is perfect.
- Brier score: are the risks the right size? That matters once a risk
  becomes "buy 2 tonnes of hay". Lower is better.
- Caught in the top 20%: if an aid programme helps one soum in five each
  winter, what share of the real dzuds does it reach? This is the number
  officials will understand.
"""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

# The aid programme in "caught in the top 20%": it helps one soum in five
# each winter.
TOP_SHARE = 0.2

# Edges of the calibration table's risk bins: 0-5%, 5-10%, 10-20%, 20-40%
# and 40-100%. About 12% of soum-winters are dzuds, so most risks should be
# low, and the bins are narrowest there.
RISK_BINS = [0, 0.05, 0.1, 0.2, 0.4, 1]


def known_rows(predictions: pd.DataFrame, label: str) -> pd.DataFrame:
    """The rows whose label is known, with the label as plain True or False.

    sklearn refuses a missing label ("Input y_true contains NaN"). With the
    <NA> rows gone, the nullable "boolean" type has nothing left to mark, and
    plain bool works everywhere in numpy and sklearn.
    """
    known = predictions[predictions[label].notna()]
    # ** because the column's name is in a variable: assign(label=...) would
    # add a column called "label", not "dzud".
    return known.assign(**{label: known[label].astype(bool)})


def caught_in_top(
    predictions: pd.DataFrame, label: str, share: float = TOP_SHARE, seed: int = 0
) -> float:
    """The share of all dzuds that fall in each winter's riskiest ``share`` of soums.

    Each winter is ranked on its own, because aid is decided one winter at a
    time. Ranked all together, the top 20% would just be the worst winters.
    The top is ``ceil(share x soums)`` soums, and soums with the same risk
    are put in a random order. NaN when there is no dzud to catch.
    """
    known = known_rows(predictions, label)
    dzuds = known[label].sum()
    if dzuds == 0:
        return float("nan")

    caught = 0
    for winter, winter_rows in known.groupby("winter"):
        soums = len(winter_rows)
        # A tie is settled by lottery, not by where the soum sits in the
        # table. Each winter gets its own random numbers, so its result is
        # the same whether it is scored alone or with other winters.
        tie_breaker = np.random.default_rng([seed, winter])
        # lexsort sorts by its last key first: risk from high to low, then the
        # random numbers among equal risks. It returns row positions.
        order = np.lexsort((tie_breaker.random(soums), -winter_rows["risk"].to_numpy()))
        top = order[: math.ceil(share * soums)]
        caught += winter_rows[label].to_numpy()[top].sum()
    return float(caught / dzuds)


def score(predictions: pd.DataFrame, label: str) -> dict[str, float]:
    """All winters' scores together: rows, dzud_share, auc, brier and caught_top20.

    The AUC is over all winters at once, because telling a bad winter from a
    calm one is most of what the forecast is for.
    """
    known = known_rows(predictions, label)
    return {
        "rows": len(known),
        "dzud_share": float(known[label].mean()),
        "auc": roc_auc_score(known[label], known["risk"]),
        "brier": brier_score_loss(known[label], known["risk"]),
        "caught_top20": caught_in_top(known, label),
    }


def scores_by_winter(predictions: pd.DataFrame, label: str) -> pd.DataFrame:
    """One row per winter: soums, dzud_share, mean_risk, auc and caught_top20.

    auc is NaN in a winter with no dzud or only dzuds: there is no dzud and
    calm pair to compare. roc_auc_score would return NaN there too, but with
    a warning for every such winter. caught_top20 is NaN with no dzud.
    """
    known = known_rows(predictions, label)
    per_winter = []
    for winter, winter_rows in known.groupby("winter"):
        dzud = winter_rows[label]
        risk = winter_rows["risk"]
        both_kinds = dzud.nunique() == 2
        per_winter.append(
            {
                "winter": winter,
                "soums": len(winter_rows),
                "dzud_share": dzud.mean(),
                "mean_risk": risk.mean(),
                "auc": roc_auc_score(dzud, risk) if both_kinds else np.nan,
                "caught_top20": caught_in_top(winter_rows, label),
            }
        )
    return pd.DataFrame(per_winter)


def calibration(
    predictions: pd.DataFrame, label: str, bins: list[float] = RISK_BINS
) -> pd.DataFrame:
    """One row per risk bin: rows, mean_risk and dzud_share.

    The risks are the right size when dzud_share is close to mean_risk in
    every bin: of the soums given about 10%, about 10% had a dzud.
    """
    known = known_rows(predictions, label)
    # include_lowest: without it, a risk of exactly 0 falls outside the first
    # bin, (0, 0.05], and is left out.
    risk_bin = pd.cut(known["risk"], bins, include_lowest=True).rename("risk_bin")
    # observed=False keeps the empty bins, so the table always has 5 rows.
    return known.groupby(risk_bin, observed=False).agg(
        rows=("risk", "size"),
        mean_risk=("risk", "mean"),
        dzud_share=(label, "mean"),
    )
