"""Checks of the NSO tables as downloaded. They skip until `uv run python -m manul_ml.data nso` has run.

CI has no copy of the tables, so CI skips them; run them on your machine.

The December 2024 total is from the NSO's "Livestock census, Jan-Dec 2024",
published 16 January 2025:
https://downloads.1212.mn/LIw4s_EFj0rbSK-PjdqG-Ml32-0z_2eJB-caGto_.pdf
"""

import hashlib
import json

import pytest

from manul_ml import paths
from manul_ml.data.nso import read_nso

MANIFEST = paths.NSO_DIR / "manifest.json"

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists(),
    reason="NSO tables not downloaded; run `uv run python -m manul_ml.data nso`",
)

# National herd at the December 2024 census, in head.
NSO_DECEMBER_2024_HEAD = 57_647_900


@pytest.fixture(scope="module")
def nso():
    return read_nso()


def test_every_file_matches_its_manifest_hash():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    for file in manifest["files"]:
        saved = (paths.NSO_DIR / f"{file['column']}.json").read_bytes()
        assert hashlib.sha256(saved).hexdigest() == file["sha256"], file["column"]


def test_341_soums_from_1970(nso):
    # 341, not the release's 339: Tsagaannuur and Khatgal are newer soums.
    assert nso["asid"].nunique() == 341
    assert nso["year"].min() == 1970


def test_december_2024_matches_the_published_national_total(nso):
    total = nso.loc[nso["year"] == 2024, "census_dec_total"].sum()

    assert total == pytest.approx(NSO_DECEMBER_2024_HEAD, rel=0.001)


def test_deaths_cover_2013_for_only_183_soums(nso):
    # deaths_su needs all five species, so it counts soums with a full record.
    soums_with_deaths = nso.groupby("year")["deaths_su"].count()

    assert soums_with_deaths[2013] == 183


INSURANCE_MANIFEST = paths.NSO_DIR / "insurance" / "manifest.json"


@pytest.mark.skipif(
    not INSURANCE_MANIFEST.exists(),
    reason="NSO insurance table not downloaded; run `uv run python -m manul_ml.data nso --insurance-only`",
)
def test_insurance_files_match_manifest_and_have_valid_soum_counts():
    from manul_ml.data.nso import read_insurance

    manifest = json.loads(INSURANCE_MANIFEST.read_text(encoding="utf-8"))
    for file in manifest["files"]:
        saved = (paths.NSO_DIR / "insurance" / f"{file['column']}.json").read_bytes()
        assert hashlib.sha256(saved).hexdigest() == file["sha256"], file["column"]

    ins = read_insurance()
    assert ins["asid"].is_unique
    assert len(ins) >= 330
    assert (ins["insured_households"].dropna() >= 0).all()
    assert (ins["insured_head"].dropna() >= 0).all()
    assert ins["insurance_year"].min() >= 2024
