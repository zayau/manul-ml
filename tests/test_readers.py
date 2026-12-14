"""Tests for the readers that need no data, so they run on CI too."""

import pandas as pd
import pytest

from manul_ml.data.readers import add_totals, clean_herds
from manul_ml.rules import SPECIES


def test_clean_herds_units_and_totals():
    # One soum-year as Stata stores it: decimal keys, and herds in millions.
    # The census has 1,000 head of each species; the survey is missing.
    row = {"asid": 1101.0, "year": 2010.0}
    row |= {f"census_dec_{s}": 0.001 for s in SPECIES}
    row |= {f"survey_jun_{s}": float("nan") for s in SPECIES}

    out = clean_herds(pd.DataFrame([row])).iloc[0]

    assert out["census_dec_total"] == 5000
    assert out["census_dec_su"] == pytest.approx(1000 * (1 + 0.9 + 6 + 7 + 5))
    # A missing count gives a missing total, not 0, which would look like a loss.
    assert pd.isna(out["survey_jun_total"])


def test_add_totals_is_nan_when_one_species_is_missing():
    # Two soum-years in head. The second has no camel count.
    herds = pd.DataFrame({f"deaths_{species}": [10.0, 10.0] for species in SPECIES})
    herds.loc[1, "deaths_camel"] = float("nan")

    out = add_totals(herds, "deaths")

    assert out.loc[0, "deaths_total"] == 50
    assert out.loc[0, "deaths_su"] == pytest.approx(10 * (1 + 0.9 + 6 + 7 + 5))
    # 40 head would look like fewer deaths than there were.
    assert out[["deaths_total", "deaths_su"]].loc[1].isna().all()
    # A copy: the table passed in is left alone.
    assert "deaths_total" not in herds.columns
