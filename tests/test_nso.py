"""The NSO download and tables, checked on made-up API answers.

None of these touch the real API, so they run in CI: download gets a fake
ask_api through monkeypatch, and read_nso reads files written here.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from manul_ml.data import nso
from manul_ml.data.nso import (
    CREDIT,
    REGION,
    TABLES,
    YEAR,
    NsoError,
    add_nso,
    download,
    parse_column,
    read_nso,
    soum_query,
)
from manul_ml.data.readers import add_totals
from manul_ml.rules import SPECIES

SPECIES_VARIABLE = "Малын төрөл"


def jsonstat(values: list) -> dict:
    """A made-up API answer for one category: 2 soums x 2 years.

    The soums are 26534 (asid 6534) and 18301 (asid 8301). The year codes are
    positions with "0" the latest year, as in the real API: "0" is 2025 and
    "1" is 2024. ``values`` runs through every soum and year with the year
    changing fastest: 6534 in 2025, 6534 in 2024, 8301 in 2025, 8301 in 2024.
    """
    return {
        "id": [SPECIES_VARIABLE, REGION, YEAR],
        "size": [1, 2, 2],
        "updated": "2026-08-21T00:00:00Z",
        "dimension": {
            SPECIES_VARIABLE: {"category": {"index": {"1": 0}, "label": {"1": "Адуу"}}},
            REGION: {
                "category": {
                    # Listed out of order on purpose: "index" gives each
                    # code's place, not the order the codes are written in.
                    "index": {"18301": 1, "26534": 0},
                    "label": {"26534": "Хангай", "18301": "Өлгий"},
                }
            },
            YEAR: {
                "category": {
                    "index": {"0": 0, "1": 1},
                    "label": {"0": "2025", "1": "2024"},
                }
            },
        },
        "value": values,
    }


# Made-up table metadata. The region list mixes every kind of code: the
# country (0) and a region (2) have 1 digit, an aimag 3, a soum 5, a bag 7.
METADATA = {
    "variables": [
        {
            "code": SPECIES_VARIABLE,
            "values": ["0", "1", "2"],
            "valueTexts": ["Бүгд", "Адуу", "Үхэр"],
        },
        {
            "code": REGION,
            "values": ["0", "2", "265", "26501", "26534", "2653401", "18301"],
            "valueTexts": ["", "", "", "", "", "", ""],
        },
        {"code": YEAR, "values": ["0", "1"], "valueTexts": ["2025", "2024"]},
    ]
}


def test_parse_column_lines_values_up_with_soums_and_years():
    column = parse_column(jsonstat([1, 2, 3, 4]))

    assert column.index.names == [REGION, YEAR]
    assert column.loc[("26534", 2025)] == 1
    assert column.loc[("26534", 2024)] == 2
    assert column.loc[("18301", 2025)] == 3
    assert column.loc[("18301", 2024)] == 4


def test_parse_column_turns_null_into_nan():
    # A column of nothing but nulls, as for a category the NSO has no numbers
    # for. Without dtype="float64" it would be a column of None objects.
    column = parse_column(jsonstat([None, None, None, None]))

    assert column.dtype == "float64"
    assert column.isna().all()


def test_soum_query_asks_for_one_category_in_every_soum_and_year():
    query = soum_query(METADATA, "Үхэр")

    selected = {item["code"]: item["selection"]["values"] for item in query}
    assert selected == {
        SPECIES_VARIABLE: ["2"],  # Үхэр's code
        REGION: ["26501", "26534", "18301"],  # the 5-digit codes only
        YEAR: ["0", "1"],  # every year
    }


def test_soum_query_refuses_more_values_than_allowed():
    # 1 category x 3 soums x 2 years is 6 values.
    with pytest.raises(ValueError, match="6 values"):
        soum_query(METADATA, "Адуу", max_values=5)


def test_soum_query_refuses_a_category_the_table_lacks():
    with pytest.raises(NsoError, match="Тэмээ"):
        soum_query(METADATA, "Тэмээ")


# One table with two columns, so download makes three requests, not twenty.
TWO_COLUMNS = {
    "DT_TEST": {
        "path": "Livestock/DT_TEST.px",
        "columns": {"Адуу": "census_dec_horse", "Үхэр": "census_dec_cattle"},
    }
}


def fake_api(url: str, query: list | None = None) -> bytes:
    """Answers like the API: the metadata for a GET, the numbers for a POST."""
    answer = METADATA if query is None else jsonstat([1, 2, 3, 4])
    return json.dumps(answer).encode()


def test_download_writes_each_column_and_then_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(nso, "ask_api", fake_api)

    written = download(tmp_path, tables=TWO_COLUMNS, pause_s=0)

    names = ["census_dec_horse.json", "census_dec_cattle.json", "manifest.json"]
    assert [path.name for path in written] == names
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["credit"] == CREDIT
    horse = manifest["files"][0]
    assert horse["category"] == "Адуу"
    assert horse["column"] == "census_dec_horse"
    assert horse["nso_updated"] == "2026-08-21T00:00:00Z"
    saved = (tmp_path / "census_dec_horse.json").read_bytes()
    assert horse["sha256"] == hashlib.sha256(saved).hexdigest()


def test_a_download_cut_short_leaves_no_manifest(tmp_path, monkeypatch):
    # A manifest from an earlier, complete download.
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    answers = 0

    def fails_on_the_second_column(url, query=None):
        nonlocal answers
        if query is not None:
            answers += 1
            if answers == 2:
                raise NsoError("the NSO refused")
        return fake_api(url, query)

    monkeypatch.setattr(nso, "ask_api", fails_on_the_second_column)

    with pytest.raises(NsoError):
        download(tmp_path, tables=TWO_COLUMNS, pause_s=0)

    # The first column was saved, but without a manifest read_nso won't use it.
    assert (tmp_path / "census_dec_horse.json").exists()
    assert not (tmp_path / "manifest.json").exists()


def write_download(nso_dir, values: list) -> None:
    """Write what download would: every column in TABLES, then the manifest."""
    files = []
    for table_id, table in TABLES.items():
        for category, column in table["columns"].items():
            answer = json.dumps(jsonstat(values))
            (nso_dir / f"{column}.json").write_text(answer, encoding="utf-8")
            files.append({"table": table_id, "category": category, "column": column})
    manifest = json.dumps({"files": files}, ensure_ascii=False)
    (nso_dir / "manifest.json").write_text(manifest, encoding="utf-8")


def test_read_nso_gives_head_totals_and_sheep_units(tmp_path):
    # In thousands, as the NSO counts: 1.5 is 1,500 head of every species.
    write_download(tmp_path, [1.5, 1.0, 2.0, None])

    table = read_nso(tmp_path)

    # The region digit is cut off the code: 26534 is asid 6534.
    assert table[["asid", "year"]].values.tolist() == [
        [6534, 2024],
        [6534, 2025],
        [8301, 2024],
        [8301, 2025],
    ]
    row = table.set_index(["asid", "year"]).loc[(6534, 2025)]
    assert row["census_dec_horse"] == 1500
    assert row["herder_households"] == 1500
    assert row["census_dec_total"] == 5 * 1500
    # Sheep units: 1 + 0.9 + 6 + 7 + 5 = 19.9 per head of each species.
    assert row["deaths_su"] == pytest.approx(1500 * 19.9)
    assert row["young_su"] == pytest.approx(1500 * 19.9)


def test_read_nso_without_a_download_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="uv run python -m manul_ml.data nso"):
        read_nso(tmp_path)


def census(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """A census table from (asid, year, head of each species) rows."""
    table = pd.DataFrame(rows, columns=["asid", "year", "head"])
    for species in SPECIES:
        table[f"census_dec_{species}"] = table["head"].astype(float)
    return add_totals(table.drop(columns="head"), "census_dec")


def release() -> pd.DataFrame:
    """Soum 1 in the release, 2013 and 2014, with one column the NSO lacks."""
    table = census([(1, 2013, 100), (1, 2014, 100)])
    table["ndvi_landsat"] = 0.5
    return table


def nso_table() -> pd.DataFrame:
    """Soum 1 in the NSO, 2013 to 2015, plus soum 2, which the release lacks."""
    table = census([(1, 2013, 200), (1, 2014, 300), (1, 2015, 400), (2, 2015, 50)])
    table["herder_households"] = 10.0
    return table


def test_add_nso_takes_the_release_before_2014_and_the_nso_from_2014():
    combined = add_nso(release(), nso_table()).set_index("year")

    # Before 2014 the NSO's counts are rounded, so the release's are kept.
    assert combined.loc[2013, "census_dec_sheep"] == 100
    # From 2014 the NSO's are exact, and win.
    assert combined.loc[2014, "census_dec_sheep"] == 300
    # The release has no 2015, so the row comes from the NSO alone.
    assert combined.loc[2015, "census_dec_sheep"] == 400


def test_add_nso_fills_a_missing_species_and_recounts_the_total():
    soum_year = release()
    soum_year.loc[soum_year["year"] == 2013, "census_dec_goat"] = np.nan
    soum_year = add_totals(soum_year, "census_dec")  # 2013's total is now NaN

    combined = add_nso(soum_year, nso_table()).set_index("year")

    # The goats come from the NSO, and the total counts them.
    assert combined.loc[2013, "census_dec_goat"] == 200
    assert combined.loc[2013, "census_dec_total"] == 4 * 100 + 200


def test_add_nso_keeps_the_release_soums_and_puts_new_columns_last():
    combined = add_nso(release(), nso_table())

    assert combined["asid"].unique().tolist() == [1]  # soum 2 is dropped
    assert combined.columns.tolist() == [*release().columns, "herder_households"]


INSURANCE_METADATA = {
    "variables": [
        {
            "code": "Үзүүлэлт",
            "values": ["0", "1", "2"],
            "valueTexts": [
                "Даатгалд хамрагдсан өрх",
                "Даатгуулсан малын тоо",
                "Хураамжийн орлого",
            ],
        },
        {
            "code": REGION,
            "values": ["0", "2", "265", "26501", "26534", "18301"],
            "valueTexts": ["", "", "", "", "", ""],
        },
        {
            "code": YEAR,
            "values": ["0", "1", "2"],
            "valueTexts": ["2025", "2024", "2023"],
        },
    ]
}


def insurance_jsonstat(values: list, regions: dict[str, int] | None = None) -> dict:
    """Made-up IBLI JSON-stat answer (2 soums x 2 years, exact counts)."""
    region_index = regions or {"18301": 1, "26534": 0}
    return {
        "id": ["Үзүүлэлт", REGION, YEAR],
        "size": [1, len(region_index), 2],
        "updated": "2026-08-21T00:00:00Z",
        "dimension": {
            "Үзүүлэлт": {
                "category": {
                    "index": {"0": 0},
                    "label": {"0": "Даатгалд хамрагдсан өрх"},
                }
            },
            REGION: {
                "category": {
                    "index": region_index,
                    "label": {code: code for code in region_index},
                }
            },
            YEAR: {
                "category": {
                    "index": {"0": 0, "1": 1},
                    "label": {"0": "2025", "1": "2024"},
                }
            },
        },
        "value": values,
    }


def test_insurance_query_selects_soums_and_recent_years():
    query = nso.insurance_query(
        INSURANCE_METADATA, "Даатгалд хамрагдсан өрх", recent_years=2
    )
    selected = {item["code"]: item["selection"]["values"] for item in query}
    assert selected == {
        "Үзүүлэлт": ["0"],
        REGION: ["26501", "26534", "18301"],
        YEAR: ["0", "1"],
    }


def test_insurance_query_enforces_max_values_and_valid_category():
    with pytest.raises(ValueError, match="6 values"):
        nso.insurance_query(
            INSURANCE_METADATA, "Даатгалд хамрагдсан өрх", recent_years=2, max_values=5
        )
    with pytest.raises(NsoError, match="Unknown"):
        nso.insurance_query(INSURANCE_METADATA, "Unknown")


def test_download_and_read_insurance_keeps_exact_counts_and_newest_year(
    tmp_path, monkeypatch
):
    # Soum 26534 has 2025 + 2024; soum 18301 has null in 2025 and valid 2024.
    answers = {
        "0": insurance_jsonstat([86, 82, None, 15]),
        "1": insurance_jsonstat([7673, 11837, None, 1200]),
    }

    def fake_insurance_api(url: str, query: list | None = None) -> bytes:
        if query is None:
            return json.dumps(INSURANCE_METADATA).encode()
        ind = next(
            item["selection"]["values"][0]
            for item in query
            if item["code"] == "Үзүүлэлт"
        )
        return json.dumps(answers[ind]).encode()

    monkeypatch.setattr(nso, "ask_api", fake_insurance_api)

    written = nso.download_insurance(tmp_path, pause_s=0)
    assert [p.name for p in written] == [
        "insured_households.json",
        "insured_head.json",
        "manifest.json",
    ]

    df = nso.read_insurance(tmp_path).set_index("asid")
    # Exact counts (NOT multiplied by 1,000) and newest non-null year per soum.
    assert df.loc[6534, "insurance_year"] == 2025
    assert df.loc[6534, "insured_households"] == 86
    assert df.loc[6534, "insured_head"] == 7673
    assert df.loc[8301, "insurance_year"] == 2024
    assert df.loc[8301, "insured_households"] == 15
    assert df.loc[8301, "insured_head"] == 1200


def test_read_insurance_rejects_duplicate_asid_and_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="--insurance-only"):
        nso.read_insurance(tmp_path)

    # Two distinct 5-digit region codes that strip to the same 4-digit asid (6534).
    dup_regions = {"26534": 0, "16534": 1}
    files = []
    for col in ("insured_households", "insured_head"):
        (tmp_path / f"{col}.json").write_text(
            json.dumps(insurance_jsonstat([10, 9, 5, 4], regions=dup_regions)),
            encoding="utf-8",
        )
        files.append({"table": "DT_NSO_0700_007V2", "category": col, "column": col})
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": files}), encoding="utf-8"
    )

    with pytest.raises(NsoError, match="same asid"):
        nso.read_insurance(tmp_path)
