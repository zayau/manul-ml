"""Readers that turn the Purevjav et al. (2025) release into tidy tables.

The release (doi:10.5061/dryad.bg79cnpmz) keeps its tables in Stata's ``.dta``
format, with short column codes, herds in millions and Mongolian names in a
broken encoding. Each reader loads only the columns it needs, gives them
readable names and fixes types and units, so the rest of Manul never sees
those quirks. Adapted from the readers of the mongolia-desertification study.

Time rules in ``wrk_soum.dta``. Every feature and label depends on them, and
getting one wrong lets the model see the future:

- Weather and greenness: year t runs from September t-1 to August t. So the
  winter of year 2010 is December 2009 to February 2010, the 2009-10 dzud,
  and its summer is June to August 2010.
- Census (``census_dec_*``, from ``cen_*``): the December census of calendar
  year t, counted after the winter and the summer of year t. The release has
  no December 2024 census.
- Survey (``survey_jun_*``, from ``svy_*``): the June survey of year t, from
  2016 on. June 2024 is the only count in the release after the 2023-24 dzud.
- The release's own sheep-unit columns (``su_cen_*``) hold the census of
  December t-1 under year t; ``check_herd_timing`` proves it. We leave them
  out and compute sheep units from ``cen_*`` instead.
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

from manul_ml.data.release import raw_file
from manul_ml.rules import SHEEP_UNITS, SPECIES

# Weather is measured on each soum's two seasonal grazing ranges. The release
# codes a column as range_season_measure, such as wgr_wtr_sf; we spell out the
# season and the measure, so that column becomes wr_winter_snowfall_mm.
RANGES = {
    "wgr": "wr",  # winter-spring range, where herds spend December to May
    "sgr": "sr",  # summer-autumn range, used June to November
}
SEASONS = {
    "aut": "autumn",  # September to November
    "wtr": "winter",  # December to February
    "spr": "spring",  # March to May
    "smr": "summer",  # June to August
}
MEASURES = {
    "sc": "snow_cover_pct",  # mean share of the range under snow, %
    "sf": "snowfall_mm",  # total over the season
    "sd": "snow_density",  # mean, kg/m³
    "prec": "precip_mm",  # total over the season, snow included
    "tmp_ave": "temp_c",  # mean temperature, °C
    "tmp_neg": "frost_degree_days",  # degrees below 0 °C, added up over the days
    "ced1": "days_below_minus30",  # days colder than -30 °C
    "ws_ave": "wind_ms",  # mean wind speed, m/s
}
# Three nested loops: 2 ranges x 4 seasons x 8 measures = 64 columns.
WEATHER = {
    f"{r}_{s}_{m}": f"{rn}_{sn}_{mn}"
    for r, rn in RANGES.items()
    for s, sn in SEASONS.items()
    for m, mn in MEASURES.items()
}
CENSUS = {f"cen_{s}": f"census_dec_{s}" for s in SPECIES}  # millions of head
SURVEY = {f"svy_{s}": f"survey_jun_{s}" for s in SPECIES}  # millions of head
# NDVI, a satellite measure of how green the pasture is. The release's ``ndvi``
# is the same series as its Landsat NDVI (1985 on); MODIS starts in 2000.
GREENNESS = {"ndvi": "ndvi_landsat", "modis_ndvi_na_ave": "ndvi_modis"}

# Every column read_soum_year keeps: release code -> our name.
SOUM_YEAR_COLUMNS = {**CENSUS, **SURVEY, **WEATHER, **GREENNESS}

# The two herd sources, as prefixes of our column names.
HERD_PREFIXES = ("census_dec", "survey_jun")

# Columns of mn_soum_db.dta we keep: release code -> our name. ``_ID`` links a
# soum's names to its outline in mn_soum_xy.dta.
NAME_COLUMNS = {
    "_ID": "map_id",
    "aimag_eng": "aimag_en",
    "soum_eng": "soum_en",
    "aimag_mng": "aimag_mn",
    "soum_mng": "soum_mn",
    "soum_area": "area_km2",
}


def add_totals(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Return a copy of df with a herd's total and its sheep units added.

    Reads the five species columns ``{prefix}_sheep`` to ``{prefix}_camel``
    and adds two columns:

    - ``{prefix}_total``: all five species added up, in the same unit as the
      species columns (head, for the census and the survey).
    - ``{prefix}_su``: the same herd in sheep units, each species times its
      weight in ``SHEEP_UNITS``.

    Both are NaN when any species is missing. Adding up only the species that
    are there would give a total that is too small, which would look like a
    herd loss.
    """
    df = df.copy()
    columns = [f"{prefix}_{name}" for name in SPECIES]
    # Name the columns after the species alone, so that mul() pairs each one
    # with its weight in SHEEP_UNITS by name, not by position.
    herd = df[columns].set_axis(SPECIES, axis=1)
    # min_count: the sum is NaN unless all five species have a value.
    df[f"{prefix}_total"] = herd.sum(axis=1, min_count=len(SPECIES))
    df[f"{prefix}_su"] = herd.mul(pd.Series(SHEEP_UNITS)).sum(
        axis=1, min_count=len(SPECIES)
    )
    return df


def clean_herds(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the key types and herd units of a renamed soum-year table.

    Takes a table with ``asid``, ``year`` and the ``census_dec_*`` and
    ``survey_jun_*`` columns, and returns a copy in which:

    - ``asid`` and ``year`` are integers. Stata stores them as decimals, which
      would not match the integer codes of the map tables.
    - Herd counts are in head instead of millions.
    - Each herd source gains ``_total`` (head) and ``_su`` (sheep units); see
      ``add_totals``.
    """
    df = df.copy()
    df[["asid", "year"]] = df[["asid", "year"]].astype("int64")

    for prefix in HERD_PREFIXES:
        columns = [f"{prefix}_{name}" for name in SPECIES]
        # Millions to head. Rounding removes float noise such as 103000.00000001.
        df[columns] = (df[columns] * 1e6).round()
        df = add_totals(df, prefix)
    return df


def read_soum_year(raw_dir: Path | None = None) -> pd.DataFrame:
    """One row per soum and year: 339 soums x 1970-2024, with readable names.

    Columns: ``asid`` (the soum code), ``year`` (see the time rules at the top),
    herds from the December census and the June survey with their totals and
    sheep units (see ``clean_herds``), weather on both grazing ranges in every
    season (1981 on) and NDVI (Landsat 1985 on, MODIS 2000 on). Values that
    are not in the release are NaN.
    """
    # Read only the 78 of 501 columns we keep, which is much faster.
    # *SOUM_YEAR_COLUMNS unpacks the dict's keys, the release's codes.
    df = pd.read_stata(
        raw_file("wrk_soum.dta", raw_dir),
        columns=["asid", "year", *SOUM_YEAR_COLUMNS],
    )
    df = df.rename(columns=SOUM_YEAR_COLUMNS)
    return clean_herds(df).sort_values(["asid", "year"]).reset_index(drop=True)


def check_herd_timing(raw_dir: Path | None = None) -> dict[str, float]:
    """Measure which December the release's ``su_cen_total`` holds.

    Rebuilds sheep units from the head counts (``cen_*`` x ``SHEEP_UNITS``) and
    compares them with ``su_cen_total`` twice: against the same year, and
    against the year before. Returns the largest gap in each case, in millions
    of sheep units.

    On the release, the gap is about 0.67 for "same year" and about 1e-7, a
    rounding error, for "year before". So ``su_cen_total`` under year t is the
    census of December t-1.
    """
    columns = ["asid", "year", "su_cen_total"] + [f"cen_{name}" for name in SPECIES]
    census = pd.read_stata(raw_file("wrk_soum.dta", raw_dir), columns=columns)
    census["asid"] = census["asid"].astype(int)
    census["year"] = census["year"].astype(int)
    census = census.sort_values(["asid", "year"])
    rebuilt = sum(
        weight * census[f"cen_{name}"] for name, weight in SHEEP_UNITS.items()
    )
    # Each soum has one row for every year, so within a soum the row before
    # is the year before.
    year_before = rebuilt.groupby(census["asid"]).shift(1)
    return {
        "same year": float((census["su_cen_total"] - rebuilt).abs().max()),
        "year before": float((census["su_cen_total"] - year_before).abs().max()),
    }


def read_soum_names(raw_dir: Path | None = None) -> pd.DataFrame:
    """Soum codes, names in English and Mongolian, area and ecological zone.

    One row per soum. ``map_id`` links each soum to its outline in
    ``read_soum_outlines``. ``area_km2`` is the soum's area in km². ``zone`` is
    the soum's dominant ecological zone, from desert to mountain taiga. It
    comes from the soum table, where it is the same in every year.

    The Mongolian names were saved as UTF-8 bytes but read back as Latin-1,
    which turns Ховд into ``Ð¥Ð¾Ð²Ð´``. Encoding that text as Latin-1 gives back
    the original bytes, and decoding those as UTF-8 gives back the name.
    """
    names = pd.read_stata(
        raw_file("mn_soum_db.dta", raw_dir), columns=["asid", *NAME_COLUMNS]
    )
    for column in ["aimag_mng", "soum_mng"]:
        names[column] = names[column].str.encode("latin-1").str.decode("utf-8")
    names = names.rename(columns=NAME_COLUMNS)
    names[["map_id", "asid"]] = names[["map_id", "asid"]].astype("int64")

    zones = pd.read_stata(
        raw_file("wrk_soum.dta", raw_dir), columns=["asid", "eco"]
    ).drop_duplicates("asid")
    zones["asid"] = zones["asid"].astype("int64")
    # validate= makes the merge fail if a soum appears twice on either side,
    # instead of quietly duplicating rows.
    return names.merge(
        zones.rename(columns={"eco": "zone"}), on="asid", validate="one_to_one"
    )


def read_soum_outlines(raw_dir: Path | None = None) -> gpd.GeoSeries:
    """Soum outlines as polygons in longitude and latitude, indexed by ``map_id``.

    The map is in Stata's format: one row per point of an outline, with an
    empty row before each soum. Each of the 339 soums is one outline. The
    lowercase columns ``_x`` and ``_y`` are longitude and latitude; the
    uppercase ones are projected plotting coordinates, which we don't use.
    """
    points = pd.read_stata(
        raw_file("mn_soum_xy.dta", raw_dir), columns=["_ID", "_x", "_y"]
    )
    points = points.dropna(subset=["_x", "_y"])  # the empty row before each soum
    outlines = {
        int(map_id): shapely.Polygon(zip(group["_x"], group["_y"]))
        for map_id, group in points.groupby("_ID", sort=False)
    }
    # A GeoSeries built from a dict uses its keys as the index. EPSG:4326 is
    # plain longitude and latitude (WGS 84).
    return gpd.GeoSeries(outlines, crs="EPSG:4326").rename_axis("map_id")


def cut_enclosed(outlines: gpd.GeoSeries) -> gpd.GeoSeries:
    """Cut each soum that lies inside another out of the soum around it.

    Five aimag centres, such as Zuunmod inside Sergelen, are drawn as small
    soums inside the outline of the soum around them, and that outline covers
    them too. Without the cut, a point in Zuunmod would be in two soums. The
    cut leaves a hole in the outer soum.

    Neighbouring soums also overlap in thin slivers, at most 0.08% of a soum,
    from how their borders were drawn. This leaves those alone.
    """
    geoms = outlines.to_numpy().copy()  # a copy, so the input stays unchanged
    # Every pair where outline inner[k] lies within outline outer[k]. The
    # spatial index only compares outlines whose bounding boxes overlap.
    inner, outer = outlines.sindex.query(geoms, predicate="within")
    for i, j in zip(inner, outer):
        if i != j:  # every outline lies within itself
            geoms[j] = geoms[j].difference(geoms[i])
    return gpd.GeoSeries(geoms, index=outlines.index, crs=outlines.crs)


def read_soums(raw_dir: Path | None = None) -> gpd.GeoDataFrame:
    """One row per soum: codes, names, area, zone and outline, sorted by ``asid``.

    The table behind ``soums.geoparquet``, and later the soum map and the soums
    table in PostGIS. Outlines are in longitude and latitude, with the enclosed
    aimag centres cut out.
    """
    outlines = cut_enclosed(read_soum_outlines(raw_dir)).rename("geometry")
    # right_index=True matches each soum's map_id with the outlines' index.
    soums = read_soum_names(raw_dir).merge(
        outlines, left_on="map_id", right_index=True, validate="one_to_one"
    )
    soums = gpd.GeoDataFrame(
        soums.drop(columns="map_id"), geometry="geometry", crs="EPSG:4326"
    )
    return soums.sort_values("asid").reset_index(drop=True)
