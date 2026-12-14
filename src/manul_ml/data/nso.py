"""Herds, deaths, young animals and herder households by soum, from the NSO.

The National Statistics Office of Mongolia (NSO) publishes these for every
soum and year on www.1212.mn, through an API. The release stops at the
December 2023 census and has none of the other three; the NSO has them all,
up to its latest December census.

``download`` saves the API's answers as they are, one JSON file per column,
and then a manifest. ``read_nso`` turns the files into one table, and
``add_nso`` fills soum_year from it.

The NSO's terms of use (https://www.nso.mn/en/terms_of_use) allow at most one
request a second and 100,000 values in one answer. Its open data is under
CC BY 4.0, so anything built from it has to credit the NSO with ``CREDIT``.
"""

import hashlib
import json
import math
import ssl
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import certifi
import pandas as pd

from manul_ml import paths
from manul_ml.data.readers import add_totals

# The NSO's API, in Mongolian: category names such as Адуу are matched in it.
API = "https://data.1212.mn/api/v1/mn/NSO"

# The credit the terms of use ask for, in Mongolian, then in English.
CREDIT = (
    "Эх сурвалж: Монгол Улсын Үндэсний Статистикийн Хороо, www.1212.mn"
    " / Source: National Statistics Office of Mongolia, www.1212.mn"
)
LICENCE = "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"

MAX_VALUES = 100_000  # the most values one answer may hold, from the terms
PAUSE_S = 1.5  # seconds to wait after each request; the terms allow one a second
TIMEOUT_S = 120  # seconds to wait for one answer before giving up

# The names of the region and year variables, the same in every table.
REGION = "Бүс"
YEAR = "Он"

# The NSO's species names, and ours.
SPECIES_MN = {
    "Адуу": "horse",
    "Үхэр": "cattle",
    "Тэмээ": "camel",
    "Хонь": "sheep",
    "Ямаа": "goat",
}

# Each table we download: where it is in the API, and which of its categories
# we keep, under which column name. All four count in thousands, households
# too. The years each one covers for the release's 339 soums are in brackets.
TABLES = {
    # Livestock counted in the December census, as in the release (1970 on;
    # before 2012 NSO leaves camel counts null in soums with zero camels,
    # giving all five species for only 268 to 308 soums a year, and before
    # 2014 counts are rounded to the nearest 100 head. All 339 soums are
    # populated and exact from 2014; add_nso uses the release before 2014).
    "DT_NSO_1001_021V1": {
        "path": "Industry, service/Livestock/DT_NSO_1001_021V1.px",
        "columns": {mn: f"census_dec_{en}" for mn, en in SPECIES_MN.items()},
    },
    # Adult animals lost to disasters such as a dzud, disease, wolves, theft
    # or any other cause but slaughter (338 soums in 2012, 181 in 2013, and
    # all 339 from 2014).
    "DT_NSO_1001_029V1": {
        "path": "Industry, service/Livestock/DT_NSO_1001_029V1.px",
        "columns": {mn: f"deaths_{en}" for mn, en in SPECIES_MN.items()},
    },
    # Young animals born in the year and raised, so still alive (1991 on).
    "DT_NSO_1001_006V2": {
        "path": "Industry, service/Livestock/DT_NSO_1001_006V2.px",
        "columns": {
            "Бойжуулсан унага": "young_horse",  # foals
            "Бойжуулсан тугал": "young_cattle",  # calves
            "Бойжуулсан ботго": "young_camel",  # camel calves
            "Бойжуулсан хурга": "young_sheep",  # lambs
            "Бойжуулсан ишиг": "young_goat",  # kids
        },
    },
    # Households that herd all year and live from their livestock (2008 on).
    "DT_NSO_1001_027V1": {
        "path": "Population, household/3_Herdsmen/DT_NSO_1001_027V1.px",
        "columns": {"Бүгд": "herder_households"},  # Бүгд: all of them
    },
}

# The NSO tables whose species columns get a total and sheep units.
HERD_PREFIXES = ("census_dec", "deaths", "young")

# The first year the NSO's soum counts are exact to the head. Before it, they
# are rounded to the nearest 100 head, while the release has exact counts. So
# add_nso prefers the release before 2014 and the NSO from 2014 on.
NSO_EXACT_FROM = 2014


class NsoError(Exception):
    """The NSO's API refused a request, or a table is not what we expect."""


def ask_api(url: str, query: list | None = None) -> bytes:
    """Ask the API for ``url`` and return its answer as bytes.

    Without a query it is a GET, which returns a table's metadata: its
    variables and their codes. With one it is a POST, which returns the
    numbers the query selects, as JSON-stat 2.0.
    """
    data = None  # urllib sends a GET when there is no data, and a POST when there is
    if query is not None:
        body = {"query": query, "response": {"format": "json-stat2"}}
        data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    # On macOS, Python checks certificates against /etc/ssl/cert.pem, which
    # lacks the authority behind www.1212.mn's (Sectigo's R46 root). certifi's
    # list has it.
    tls = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S, context=tls) as answer:
            return answer.read()
    except urllib.error.HTTPError as error:
        if error.code == 403:
            raise NsoError(
                f"the NSO refused {url} (403 Forbidden). It does that to a"
                f" request for more than {MAX_VALUES:,} values, or to more than"
                " one request a second."
            ) from error
        raise


def _filtered_query(
    metadata: dict,
    category: str,
    *,
    region_len: int,
    recent_years: int | None = None,
    max_values: int = MAX_VALUES,
) -> list[dict]:
    """Build a JSON-stat query for one category, filtered by region code length."""
    query = []
    for variable in metadata["variables"]:
        codes = variable["values"]
        if variable["code"] == REGION:
            # 1 digit is the country or a region, 3 an aimag, 5 a soum, 7 a bag.
            codes = [code for code in codes if len(code) == region_len]
        elif variable["code"] == YEAR:
            if recent_years is not None:
                # Position "0" is the newest year in NSO JSON-stat tables.
                codes = codes[:recent_years]
        else:
            names = [text.strip() for text in variable["valueTexts"]]
            if category not in names:
                raise NsoError(
                    f"{category!r} is not one of {variable['code']!r}: {names}"
                )
            codes = [codes[names.index(category)]]
        selection = {"filter": "item", "values": codes}
        query.append({"code": variable["code"], "selection": selection})

    values = math.prod(len(item["selection"]["values"]) for item in query)
    if values > max_values:
        raise ValueError(
            f"the query asks for {values:,} values; the NSO sends at most"
            f" {max_values:,}"
        )
    return query


def soum_query(
    metadata: dict, category: str, max_values: int = MAX_VALUES
) -> list[dict]:
    """A query for one category of a table, in every soum and every year.

    ``metadata`` is the table's metadata from ``ask_api``. Every table has
    three variables: the region, the year, and one more, such as the species.
    Raises NsoError if ``category`` is not a name in that third variable, and
    ValueError if the query asks for more than ``max_values`` values, which
    the API would refuse with a 403.
    """
    return _filtered_query(metadata, category, region_len=5, max_values=max_values)


def _download_tables(
    dest: Path,
    tables: dict,
    query_fn,
    pause_s: float = PAUSE_S,
) -> list[Path]:
    """Download every column of ``tables`` into ``dest``, then write the manifest."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    # Deleted first and written last: a download cut short leaves no manifest,
    # so readers ask for a new download instead of mixing old and new files.
    manifest_path.unlink(missing_ok=True)

    files = []
    written = []
    for table_id, table in tables.items():
        # quote() turns the spaces and commas of the path into %20 and %2C.
        url = f"{API}/{quote(table['path'])}"
        metadata = json.loads(ask_api(url))
        time.sleep(pause_s)
        for category, column in table["columns"].items():
            answer = ask_api(url, query_fn(metadata, category))
            time.sleep(pause_s)
            path = dest / f"{column}.json"
            path.write_bytes(answer)
            written.append(path)
            files.append(
                {
                    "table": table_id,
                    "category": category,
                    "column": column,
                    # When the NSO last changed the table.
                    "nso_updated": json.loads(answer)["updated"],
                    "sha256": hashlib.sha256(answer).hexdigest(),
                }
            )

    manifest = {
        "source": API,
        "downloaded": datetime.now(UTC).isoformat(timespec="seconds"),
        "licence": LICENCE,
        "credit": CREDIT,
        "files": files,
    }
    # ensure_ascii=False keeps the Mongolian letters readable; without it,
    # json writes each one as an escape code.
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return [*written, manifest_path]


def download(
    dest: Path | None = None, tables: dict = TABLES, pause_s: float = PAUSE_S
) -> list[Path]:
    """Download every column of ``tables`` into ``dest``, then write the manifest.

    ``dest`` defaults to ``paths.NSO_DIR``. Each column is saved as the API's
    answer, unchanged, in ``<column>.json``. Returns the paths written.
    """
    dest = Path(dest) if dest is not None else paths.NSO_DIR
    return _download_tables(dest, tables, soum_query, pause_s=pause_s)


def parse_column(data: dict) -> pd.Series:
    """One downloaded JSON-stat answer as a Series indexed by region code and year.

    JSON-stat keeps the numbers in one flat list that runs through every
    combination of categories, with the last dimension changing fastest. That
    is the order of pd.MultiIndex.from_product, so the two line up.
    """
    levels = []
    for name in data["id"]:
        category = data["dimension"][name]["category"]
        # category["index"] maps each code to its place in the list.
        codes = sorted(category["index"], key=category["index"].get)
        if name == YEAR:
            # The year itself, not its code: the codes are positions, with "0"
            # the latest year, so they all shift when the NSO adds a year.
            codes = [int(category["label"][code]) for code in codes]
        levels.append(codes)

    index = pd.MultiIndex.from_product(levels, names=data["id"])
    # dtype float64 turns the API's null into NaN.
    column = pd.Series(data["value"], index=index, dtype="float64")
    # Drop the one-category dimension, such as the species, which we asked for.
    return column.droplevel([name for name in data["id"] if name not in (REGION, YEAR)])


def read_nso(nso_dir: Path | None = None) -> pd.DataFrame:
    """One row per soum and year, from the files ``download`` wrote.

    Columns: ``asid``, ``year``, the census, deaths and young animals in head
    with a total and sheep units for each (see ``add_totals``), and
    ``herder_households``. ``nso_dir`` defaults to ``paths.NSO_DIR``.

    Holds every 5-digit region the NSO lists: 341, two more than the release's
    339 soums. The two extra codes are special-status tosgons (villages) —
    Khatgal (26770, inside Alag-Erdene soum, Khuvsgul) and Tsagaannuur
    (18340, inside Nogoonnuur soum, Bayan-Ulgii) — which report zero livestock
    and zero deaths under their own codes because their herds are counted in
    their parent soums. (Khuvsgul's Tsagaannuur soum, asid 6749, is already
    among the 339.) ``add_nso`` keeps the release's 339 soums.
    """
    nso_dir = Path(nso_dir) if nso_dir is not None else paths.NSO_DIR
    manifest_path = nso_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found. Run uv run python -m manul_ml.data nso."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    columns = {}
    for file in manifest["files"]:
        answer = (nso_dir / f"{file['column']}.json").read_text(encoding="utf-8")
        columns[file["column"]] = parse_column(json.loads(answer))
    # The DataFrame lines the Series up on their (region, year) index.
    nso = pd.DataFrame(columns).rename_axis(["region", "year"]).reset_index()
    # The NSO's code is the region digit and then our asid: 26534 is region 2
    # and asid 6534, Khangai soum.
    nso.insert(0, "asid", nso.pop("region").str[1:].astype("int64"))
    if nso.duplicated(["asid", "year"]).any():
        raise NsoError("two NSO region codes end in the same asid")

    counts = nso.columns.drop(["asid", "year"])
    nso[counts] = (nso[counts] * 1000).round()
    for prefix in HERD_PREFIXES:
        nso = add_totals(nso, prefix)
    return nso.sort_values(["asid", "year"]).reset_index(drop=True)


def add_nso(soum_year: pd.DataFrame, nso: pd.DataFrame) -> pd.DataFrame:
    """soum_year with the NSO's census filled in and its other columns added.

    Keeps the release's soums, and adds rows for the years after the release,
    up to the NSO's latest census. Each census count comes from the NSO from
    ``NSO_EXACT_FROM`` on and from the release before it; where that source
    has none, from the other. Deaths, young animals and herder households come
    from the NSO alone.
    """
    keys = ["asid", "year"]
    # Keep only the 339 soums in the release; this drops the two zero-herd tosgon
    # codes (26770 Khatgal in Khuvsgul and 18340 Tsagaannuur in Bayan-Ulgii).
    nso = nso[nso["asid"].isin(soum_year["asid"])]
    exact = nso["year"] >= NSO_EXACT_FROM
    release = soum_year.set_index(keys)
    combined = (
        nso[exact]
        .set_index(keys)
        .combine_first(release)
        .combine_first(nso[~exact].set_index(keys))
    )
    # A species filled in from the other source has to count in the total.
    combined = add_totals(combined, "census_dec").reset_index()
    new = combined.columns.difference(soum_year.columns, sort=False)
    return combined[[*soum_year.columns, *new]]


BAG_TABLES = {
    "DT_NSO_1001_021V1": TABLES["DT_NSO_1001_021V1"],
    "DT_NSO_1001_027V1": TABLES["DT_NSO_1001_027V1"],
}


def bag_query(
    metadata: dict,
    category: str,
    recent_years: int = 2,
    max_values: int = MAX_VALUES,
) -> list[dict]:
    """Query 7-digit bag codes for one category over the ``recent_years`` newest years."""
    return _filtered_query(
        metadata,
        category,
        region_len=7,
        recent_years=recent_years,
        max_values=max_values,
    )


def download_bags(dest: Path | None = None, pause_s: float = PAUSE_S) -> list[Path]:
    """Download latest bag-level census and household counts into ``data/raw/nso/bags``."""
    dest = Path(dest) if dest is not None else paths.NSO_DIR / "bags"
    return _download_tables(dest, BAG_TABLES, bag_query, pause_s=pause_s)


def read_bags(bags_dir: Path | None = None) -> pd.DataFrame:
    """Latest row per bag: code, soum_asid, name_mn, year, herd_su, herder_households."""
    bags_dir = Path(bags_dir) if bags_dir is not None else paths.NSO_DIR / "bags"
    manifest_path = bags_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found. Run uv run python -m manul_ml.data nso."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    columns, labels_mn = {}, {}
    for file in manifest["files"]:
        data = json.loads(
            (bags_dir / f"{file['column']}.json").read_text(encoding="utf-8")
        )
        columns[file["column"]] = parse_column(data)
        labels_mn.update(data["dimension"][REGION]["category"]["label"])

    df = pd.DataFrame(columns).rename_axis(["code", "year"]).reset_index()
    counts = df.columns.drop(["code", "year"])
    df[counts] = (df[counts] * 1000).round()
    df = add_totals(df, "census_dec")
    df["soum_asid"] = df["code"].str[1:5].astype("int64")
    df["name_mn"] = df["code"].map(labels_mn).str.strip()
    # Keep the newest year with any data per bag.
    df = df.dropna(subset=["census_dec_su", "herder_households"], how="all")
    latest = df.sort_values("year").drop_duplicates("code", keep="last")
    return (
        latest[
            [
                "code",
                "soum_asid",
                "name_mn",
                "year",
                "census_dec_su",
                "herder_households",
            ]
        ]
        .rename(columns={"census_dec_su": "herd_su"})
        .sort_values("code")
        .reset_index(drop=True)
    )


INSURANCE_TABLE = {
    "DT_NSO_0700_007V2": {
        "path": "Economy, environment/Money and Finance/DT_NSO_0700_007V2.px",
        "columns": {
            "Даатгалд хамрагдсан өрх": "insured_households",
            "Даатгуулсан малын тоо": "insured_head",
        },
    }
}


def insurance_query(
    metadata: dict,
    category: str,
    recent_years: int = 2,
    max_values: int = MAX_VALUES,
) -> list[dict]:
    """Query 5-digit soum codes for one IBLI indicator over ``recent_years``."""
    return _filtered_query(
        metadata,
        category,
        region_len=5,
        recent_years=recent_years,
        max_values=max_values,
    )


def download_insurance(
    dest: Path | None = None, pause_s: float = PAUSE_S
) -> list[Path]:
    """Download latest soum-level IBLI coverage into ``data/raw/nso/insurance``."""
    dest = Path(dest) if dest is not None else paths.NSO_DIR / "insurance"
    return _download_tables(dest, INSURANCE_TABLE, insurance_query, pause_s=pause_s)


def read_insurance(insurance_dir: Path | None = None) -> pd.DataFrame:
    """Latest row per soum: asid, insurance_year, insured_households, insured_head.

    DT_NSO_0700_007V2 reports exact household and head counts (not thousands).
    """
    insurance_dir = (
        Path(insurance_dir)
        if insurance_dir is not None
        else paths.NSO_DIR / "insurance"
    )
    manifest_path = insurance_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found. Run uv run python -m manul_ml.data nso --insurance-only."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    columns = {}
    for file in manifest["files"]:
        data = json.loads(
            (insurance_dir / f"{file['column']}.json").read_text(encoding="utf-8")
        )
        columns[file["column"]] = parse_column(data)

    df = pd.DataFrame(columns).rename_axis(["region", "year"]).reset_index()
    df.insert(0, "asid", df.pop("region").str[1:].astype("int64"))
    if df.duplicated(["asid", "year"]).any():
        raise NsoError("two NSO region codes end in the same asid")

    df = df.dropna(subset=["insured_households", "insured_head"], how="all")
    latest = df.sort_values("year").drop_duplicates("asid", keep="last").copy()
    for col in ("insured_households", "insured_head"):
        latest[col] = latest[col].round().astype("Int64")
    return (
        latest.rename(columns={"year": "insurance_year"})[
            ["asid", "insurance_year", "insured_households", "insured_head"]
        ]
        .sort_values("asid")
        .reset_index(drop=True)
    )
