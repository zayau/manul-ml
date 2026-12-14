"""Dzud labels for each soum and winter, from two measures of what a winter cost.

Winter t runs from December t-1 into the spring of year t and is named by the
year it ends, as in the weather columns. So winter 2010 is the 2009-10 dzud.

- Herd loss (``winter_losses``): the share of a soum's herd, in sheep units,
  that is gone between the December census of year t-1 and the December
  census of year t. The label ``dzud`` is a loss of at least ``DZUD_LOSS``.
  It is a net change: the young born in year t make up for some of the
  animals that died, were sold or were slaughtered.
- Deaths (``winter_deaths``): the adult animals that died in year t, in sheep
  units, as a share of the herd at the December t-1 census. The label
  ``dzud_deaths`` is a share of at least ``DZUD_DEATHS``. It counts deaths
  alone, but the NSO has them only for 2012 and from 2014 on (and for 181
  soums in 2013).

Where a year has a June survey but no December census, the end herd is
estimated from the survey; see ``december_from_june``. Once the NSO's census is
added (``data.nso.add_nso``), every year has a census and none is estimated.
"""

import pandas as pd

# Our definition: a soum-winter is a dzud when the herd falls by at least this
# share, in sheep units. dzud_share shows how the count of dzud soums changes
# with this choice (10% net sheep-unit loss even after spring births).
DZUD_LOSS = 0.10

# The worst real dzud loss was about 71% of a soum's herd (Jinst, 2002).
# A fall past 80% means a soum was split, merged or missed, not a dzud.
MAX_LOSS = 0.80

# A herd more than doubling over one winter has the same causes.
MAX_GAIN = 1.00

# A soum-winter is a dzud when at least this share of the herd died. Mongolia's
# index-based livestock insurance, as first designed, paid out once more than
# 6% of a soum's adult animals had died. The numbers fit: the five quietest
# winters since 2012 label 0.3% to 1.5% of soums, and 2023-24 labels 51%.
DZUD_DEATHS = 0.06


def herd_wide(soum_year: pd.DataFrame, source: str, unit: str = "su") -> pd.DataFrame:
    """One herd column as a grid: a row per soum, a column per year.

    ``source`` is ``"census_dec"`` or ``"survey_jun"``, and ``unit`` is ``"su"``
    (sheep units), ``"total"`` (head) or a species such as ``"sheep"``. A 0
    means "not counted" and becomes NaN, so it can't read as a 100% loss.
    """
    wide = soum_year.pivot(index="asid", columns="year", values=f"{source}_{unit}")
    return wide.mask(wide == 0)


def december_from_june(
    soum_year: pd.DataFrame, year: int, unit: str = "su"
) -> pd.Series:
    """Estimate each soum's December herd in ``year`` from its June survey.

    Between June and December a herd shrinks as animals are sold and
    slaughtered for winter meat. The median December/June ratio over the other
    years with both counts says by how much, soum by soum. ``year`` is left
    out of its own ratio, so the estimate can be checked on known years.
    """
    december = herd_wide(soum_year, "census_dec", unit)
    june = herd_wide(soum_year, "survey_jun", unit)
    ratio = (december / june).drop(columns=year).median(axis=1)
    return june[year] * ratio


def winter_losses(
    soum_year: pd.DataFrame, threshold: float = DZUD_LOSS
) -> pd.DataFrame:
    """One row per soum and winter, with the herd at both ends and the loss.

    Columns: asid, winter, herd_start_su, herd_end_su, end_source, loss, dzud.
    ``winter`` is the year the winter ends, as in the weather columns, so
    winter 2010 runs from the December 2009 census to the December 2010 one.
    ``end_source`` is ``"census"``, or ``"june_survey"`` where the end herd is
    estimated.
    """
    december = herd_wide(soum_year, "census_dec")
    june = herd_wide(soum_year, "survey_jun")

    end = december.copy()
    source = pd.DataFrame("census", index=end.index, columns=end.columns)

    # Years with a June survey but no December census. With the NSO's census
    # added there are none; the release alone has no December 2024.
    for year in end.columns[end.isna().all() & june.notna().any()]:
        end[year] = december_from_june(soum_year, year)
        source[year] = "june_survey"

    # Column t of start holds the census of December t-1.
    start = december.shift(1, axis=1)

    # (start - end) / start, not 1 - end / start: 1 - 90/100 is
    # 0.09999999999999998 in floating point and would miss a 10% threshold.
    loss = (start - end) / start
    loss = loss.mask((loss > MAX_LOSS) | (loss < -MAX_GAIN))

    long = (
        pd.DataFrame(
            {
                "herd_start_su": start.stack(),
                "herd_end_su": end.stack(),
                "end_source": source.stack(),
                "loss": loss.stack(),
            }
        )
        .rename_axis(["asid", "winter"])
        .reset_index()
    )
    long = long[long["winter"] > december.columns.min()].reset_index(drop=True)
    long["dzud"] = label(long["loss"], threshold)
    return long


def winter_deaths(
    soum_year: pd.DataFrame, threshold: float = DZUD_DEATHS
) -> pd.DataFrame:
    """One row per soum and winter, with the share of the herd that died.

    Columns: asid, winter, deaths_share, dzud_deaths. soum_year needs the NSO's
    ``deaths_su`` column; see ``data.nso.add_nso``. The rows are the same as
    ``winter_losses``, so the two tables line up.
    """
    deaths = soum_year.pivot(index="asid", columns="year", values="deaths_su")
    # The NSO's own measure: deaths in year t against the herd at the start of
    # the year, the December t-1 census. Deaths in year t cover January to
    # December, so most of winter t and the spring after it.
    herd_at_start = herd_wide(soum_year, "census_dec").shift(1, axis=1)
    share = deaths / herd_at_start

    long = (
        share.stack()
        .rename("deaths_share")
        .rename_axis(["asid", "winter"])
        .reset_index()
    )
    # The first year has no December census before it.
    long = long[long["winter"] > share.columns.min()].reset_index(drop=True)
    long["dzud_deaths"] = label(long["deaths_share"], threshold)
    return long


def label(loss: pd.Series, threshold: float = DZUD_LOSS) -> pd.Series:
    """True for a dzud winter, False for none, NA where the loss is unknown.

    A plain ``>=`` on NaN gives False, which would tell the model "no dzud"
    for winters we know nothing about.
    """
    return (loss >= threshold).astype("boolean").mask(loss.isna())


def dzud_share(
    losses: pd.DataFrame, thresholds: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
) -> pd.DataFrame:
    """Share of soums with a known loss at or above each threshold, by winter.

    A row per winter, a column per threshold. This is the evidence for
    choosing ``DZUD_LOSS``.
    """
    known = losses[losses["loss"].notna()]
    return pd.DataFrame(
        {t: known["loss"].ge(t).groupby(known["winter"]).mean() for t in thresholds}
    )
