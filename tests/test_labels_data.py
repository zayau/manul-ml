"""Checks of the dzud labels on the real data. They skip until it is all there.

They need the release (`uv run python -m manul_ml.data fetch FOLDER`) and the NSO's tables
(`uv run python -m manul_ml.data nso`). CI has neither, so CI skips them; run them on your machine.

The 2024 figures are from the National Statistics Office of Mongolia (NSO),
"Livestock census, Jan-Dec 2024", published 16 January 2025:
https://downloads.1212.mn/LIw4s_EFj0rbSK-PjdqG-Ml32-0z_2eJB-caGto_.pdf
It counts 57,647.9 thousand head at the end of 2024, 10.9% fewer than at the
end of 2023, and names the five aimags that lost the most adult animals.
"""

import pandas as pd
import pytest

from manul_ml import paths
from manul_ml.data.build import build, build_labels
from manul_ml.data.nso import add_nso, read_nso
from manul_ml.data.readers import read_soum_year, read_soums
from manul_ml.data.release import FILES
from manul_ml.labels import december_from_june, winter_deaths, winter_losses
from manul_ml.rules import SPECIES

RELEASE_FETCHED = all((paths.RAW_DIR / name).exists() for name in FILES)
NSO_DOWNLOADED = (paths.NSO_DIR / "manifest.json").exists()
# Both Earth Engine downloads: uv run python -m manul_ml.data weather and uv run python -m manul_ml.data greenness.
EARTH_ENGINE_DOWNLOADED = any(paths.ERA5_DIR.glob("*.parquet")) and any(
    paths.LANDSAT_DIR.glob("*.parquet")
)

pytestmark = pytest.mark.skipif(
    not (RELEASE_FETCHED and NSO_DOWNLOADED),
    reason="needs the release and the NSO tables; run `uv run python -m manul_ml.data fetch FOLDER`"
    " and `uv run python -m manul_ml.data nso`",
)

# National herd at the December 2024 census, in head.
NSO_DECEMBER_2024_HEAD = 57_647_900

# The five aimags with the most adult animals lost in 2024, most first: from
# 1.8 million in Sukhbaatar to 683 thousand in Dornogovi.
NSO_TOP_DEATHS_AIMAGS = ["Sukhbaatar", "Khentii", "Arkhangai", "Tuv", "Dornogovi"]


@pytest.fixture(scope="module")
def release():
    """soum_year from the release alone."""
    return read_soum_year()


@pytest.fixture(scope="module")
def nso():
    return read_nso()


@pytest.fixture(scope="module")
def soum_year(release, nso):
    """soum_year as build writes it: the release with the NSO's tables added."""
    return add_nso(release, nso)


@pytest.fixture(scope="module")
def soums():
    return read_soums()


@pytest.fixture(scope="module")
def share(soum_year):
    """Share of soums with a known loss that are labelled dzud, by winter."""
    return winter_losses(soum_year).groupby("winter")["dzud"].mean()


@pytest.fixture(scope="module")
def deaths_share(soum_year):
    """Share of soums with known deaths that are labelled dzud_deaths, by winter."""
    return winter_deaths(soum_year).groupby("winter")["dzud_deaths"].mean()


@pytest.mark.parametrize("winter, at_least", [(2010, 0.60), (2001, 0.50), (2024, 0.25)])
def test_dzud_winters_are_labelled_widely(share, winter, at_least):
    # 2024 measures 30.1%: lower than the June estimate gave, because the
    # census shows many soums lost less than the estimate said.
    assert share[winter] > at_least


@pytest.mark.parametrize("winter", [1989, 2007, *range(2011, 2016)])
def test_quiet_winters_are_labelled_rarely(share, winter):
    assert share[winter] < 0.05


def test_december_2024_census_matches_the_nso_total(soum_year):
    census = soum_year.loc[soum_year["year"] == 2024, "census_dec_total"].sum()
    # The estimate from the June survey, which labels used before the census
    # was added. Still worth checking: it is what a year without one would get.
    estimate = december_from_june(soum_year, 2024, unit="total").sum()

    assert census == pytest.approx(NSO_DECEMBER_2024_HEAD, rel=0.001)
    assert estimate == pytest.approx(census, rel=0.02)  # measured: 1.2% under


def test_most_2024_deaths_were_in_the_nso_aimags(soum_year, soums):
    aimag = soums.set_index("asid")["aimag_en"]
    deaths_2024 = soum_year[soum_year["year"] == 2024].set_index("asid")

    by_aimag = deaths_2024["deaths_total"].groupby(aimag).sum()

    assert by_aimag.nlargest(5).index.tolist() == NSO_TOP_DEATHS_AIMAGS


def test_release_and_nso_agree_on_almost_every_december(release, nso):
    both = release.merge(nso, on=["asid", "year"], suffixes=("_release", "_nso"))
    # A soum-December agrees when every species is within 50 head: before 2014
    # the NSO rounds its counts to the nearest 100.
    gaps = pd.DataFrame(
        {
            species: (
                both[f"census_dec_{species}_release"]
                - both[f"census_dec_{species}_nso"]
            ).abs()
            for species in SPECIES
        }
    )
    known = gaps.notna().all(axis=1)

    agree = (gaps[known] <= 50).all(axis=1).mean()

    assert agree > 0.98  # measured: 99.0% of 16,106 soum-Decembers


# Soums whose December count the release mixed up, which made the next winter
# look like a dzud. Zavkhan's December 2014 has Zuungovi's herd added on top,
# Davst's December 2014 is 26,406 head too many, and Binder's December 2018 is
# Bayankhutag's herd. The NSO's counts, used from 2014 on, fit the years
# around them.
MIXED_UP = [(8513, 2015), (8510, 2015), (2322, 2019)]  # (asid, winter)


@pytest.mark.parametrize("asid, winter", MIXED_UP)
def test_mixed_up_soums_are_no_longer_dzuds(release, soum_year, asid, winter):
    def dzud(table):
        losses = winter_losses(table).set_index(["asid", "winter"])
        return losses.loc[(asid, winter), "dzud"]

    assert dzud(release)  # with the release's mixed-up count
    assert not dzud(soum_year)  # with the NSO's


# The five quietest winters since the NSO started counting deaths. 2013 is
# left out: only 181 of the 339 soums have deaths that year.
@pytest.mark.parametrize("winter", [2012, 2014, 2015, 2022, 2025])
def test_quiet_winters_have_few_deaths_dzuds(deaths_share, winter):
    assert deaths_share[winter] < 0.02


def test_half_the_soums_lost_6_percent_to_deaths_in_2024(deaths_share):
    assert deaths_share[2024] > 0.45  # measured: 50.6%


def test_2020_herds_shrank_by_more_than_they_died(share, deaths_share):
    # Winter 2020 labels 20.8% of soums by net loss but 9.2% by deaths: many
    # herds fell by 10% or more without 6% of them dying. The net loss also
    # counts the animals sold and slaughtered.
    assert deaths_share[2020] < share[2020] / 2


def test_deaths_and_net_loss_rank_soum_winters_alike(soum_year):
    losses = winter_losses(soum_year)
    deaths = winter_deaths(soum_year)
    both = losses.merge(deaths, on=["asid", "winter"]).dropna(
        subset=["loss", "deaths_share"]
    )

    correlation = both["loss"].corr(both["deaths_share"], method="spearman")

    assert correlation > 0.5  # measured: 0.58 over 4,546 soum-winters


# build adds the weather and the greenness, so this one needs them as well.
@pytest.mark.skipif(
    not EARTH_ENGINE_DOWNLOADED,
    reason="weather or greenness not downloaded; run `uv run python -m manul_ml.data weather` and"
    " `uv run python -m manul_ml.data greenness`",
)
def test_build_labels_writes_the_table_and_the_map(tmp_path):
    build(out_dir=tmp_path)

    labels_path, map_path = build_labels(tmp_path, tmp_path)

    labels = pd.read_parquet(labels_path)
    # One row per soum and winter, from 1971 to the newest year in the weather.
    assert labels["winter"].min() == 1971
    assert len(labels) == 339 * labels["winter"].nunique()
    assert labels["dzud"].dtype == "boolean"
    assert labels["dzud_deaths"].dtype == "boolean"
    assert map_path.stat().st_size > 100_000
