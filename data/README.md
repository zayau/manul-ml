# Data (not committed)

Git tracks this README and the trained models in `models/`. Raw and processed data stay on your machine:

- `raw/dryad/`: the release files, copied in and hash-checked by `uv run python -m manul_ml.data fetch`
- `raw/nso/`: the NSO tables, downloaded by `uv run python -m manul_ml.data nso`, with `manifest.json`
- `raw/era5land/`: the weather per soum, one file per row year, downloaded by `uv run python -m manul_ml.data weather`
- `raw/landsat/`: the greenness (Landsat NDVI) per soum, one file per summer, downloaded by `uv run python -m manul_ml.data greenness`
- `processed/`: the tables written by `uv run python -m manul_ml.data build`, `uv run python -m manul_ml.data labels`, `uv run python -m manul_ml.data features`, `uv run python -m manul_ml.backtest`, `uv run python -m manul_ml.forecast predict` and `uv run python -m manul_ml.replay`
- `models/`: the forecast models, written by `uv run python -m manul_ml.forecast train`

## Sources

### The release

The replication release of Purevjav et al. (2025), *Science*, on Dryad:
[doi:10.5061/dryad.bg79cnpmz](https://doi.org/10.5061/dryad.bg79cnpmz), licence CC0.
Manul uses three of its files:

| File | What it holds |
| --- | --- |
| `wrk_soum.dta` | One row per soum and year, 1970–2024: livestock census and survey, weather on the seasonal grazing ranges, NDVI |
| `mn_soum_db.dta` | Soum codes, names in English and Mongolian, area |
| `mn_soum_xy.dta` | Soum outlines, one point per row |

### The NSO tables

The National Statistics Office of Mongolia publishes its livestock census by soum at
[data.1212.mn](https://data.1212.mn), with an open API. `uv run python -m manul_ml.data nso` downloads the
soum tables below, the bag-level census and household tables, and the soum-level
Index-Based Livestock Insurance (IBLI) coverage table. To refresh only bags or
insurance, run `uv run python -m manul_ml.data nso --bags-only` or `uv run python -m manul_ml.data nso --insurance-only`.

| NSO table | What it holds | By soum from |
| --- | --- | --- |
| DT_NSO_1001_021V1 | December census by species | 1970 (rounded to hundreds of head until 2013, and every soum only from 2014) |
| DT_NSO_1001_029V1 | Adult animals that died over the year, by species | 2012 (2013 covers only 181 of the 339 soums) |
| DT_NSO_1001_006V2 | Young animals raised over the year, by species | 1991 |
| DT_NSO_1001_027V1 | Herder households | 2008 |
| DT_NSO_0700_007V2 | Index-Based Livestock Insurance (IBLI): insured households and insured livestock head (exact counts, for soum statistics only — not an ML feature) | 2010 (latest 2 years downloaded) |

They add December 2024 and 2025, which the release lacks, and a count of deaths for a
second dzud label. How the two sources are combined is in `add_nso`
(`src/manul_ml/data/nso.py`).

**Terms of use.** The NSO's data are open under CC BY 4.0. Anything we publish with
them, such as a map, a slide or a dashboard, must carry this credit
(`CREDIT` in `nso.py`):

> Эх сурвалж: Монгол Улсын Үндэсний Статистикийн Хороо, www.1212.mn / Source: National Statistics Office of Mongolia, www.1212.mn

Name the licence too (CC BY 4.0). It must not suggest that the NSO endorses Manul or use its logo. The API allows 1 request
a second and 100,000 values a request; `uv run python -m manul_ml.data nso` waits 1.5 seconds between requests.

The NSO revises its tables, so there are no fixed hashes as for the release. Instead
`raw/nso/manifest.json` records the day of the download, the NSO's own "updated" date
for each table and a hash of each file. Two copies with the same hashes hold the same
numbers; download again to pick up a revision.

### The weather

ERA5-Land, a reanalysis from the Copernicus Climate Change Service (C3S) at ECMWF, read
from Google Earth Engine as daily aggregates
([`ECMWF/ERA5_LAND/DAILY_AGGR`](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR)).
It is the source the release used for its weather. `uv run python -m manul_ml.data weather` aggregates seven
columns over each soum, one Parquet file per row year from 1981:

| Column | Season | ERA5-Land band, how the days are combined |
| --- | --- | --- |
| `sr_summer_precip_mm` | June to August | `total_precipitation_sum`, summed |
| `sr_summer_temp_c` | June to August | `temperature_2m`, averaged |
| `wr_autumn_snowfall_mm` | September to November, before the winter | `snowfall_sum`, summed |
| `wr_autumn_snow_cover_pct` | September to November, before the winter | `snow_cover`, averaged |
| `wr_dec_snow_cover_pct` | December, start of the winter | `snow_cover`, averaged |
| `wr_dec_snowfall_mm` | December, start of the winter | `snowfall_sum`, summed |
| `wr_dec_days_below_minus30` | December, start of the winter | `temperature_2m_min`, count of days below −30 °C |

`uv run python -m manul_ml.data build` uses these seven columns for every year in place of the release's
summer and autumn columns (plus the three December columns that the release lacked).
The release measured them over each soum's grazing ranges, ours over the whole soum, so
the past and the present are measured the same way. Over 1981-2024 the four shared
columns agree closely (correlations 0.95 to 0.98; our summer rain is about 3% higher).
The release's other weather columns stay in `soum_year`, but no feature reads them.

A column counts only once its season is over (with ERA5-Land's ~1-week publication lag),
so a half-finished season is never read as a drought or mild winter. A row year with no
finished season gets no file yet. Files already on disk are skipped, so a later season in
the same row year needs `--refresh`:

- Early December (~8 Dec 2026): `uv run python -m manul_ml.data weather` creates `2027.parquet` with autumn
  2026 (`wr_autumn_*`), which the **1 December** (`--issue dec`) forecast needs. Its
  December and summer columns stay empty.
- Early January (~8 Jan 2027): `uv run python -m manul_ml.data weather --first 2027 --refresh` adds December
  2026 (`wr_dec_*`), which the **1 January** (`--issue jan`) forecast needs.
- Early September (~8 Sep 2027): `uv run python -m manul_ml.data weather --first 2027 --refresh` fills in
  summer 2027 (`sr_summer_*`) for the following winter.

**Terms of use.** ERA5-Land is under the
[Copernicus licence](https://apps.ecmwf.int/datasets/licences/copernicus/). Anything we
publish that is made from it, such as a risk map, must carry this notice:

> Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

### The greenness

NDVI, a satellite measure of how green the pasture is, from Landsat Collection 2 surface
reflectance on Google Earth Engine. `uv run python -m manul_ml.data greenness` averages each summer's (June to
August) NDVI over the clear land pixels of each soum, with cloud, cloud shadow, snow and
water masked, at 250 m. It writes one Parquet file per row year from 1986, under the
release's column name, `ndvi_landsat`.

| Summers | Satellites |
| --- | --- |
| 1986-1998 | Landsat 5 |
| 1999-2011 | Landsat 5 and 7 |
| 2012 | Landsat 7 |
| 2013-2020 | Landsat 7 and 8 |
| 2021 | Landsat 7, 8 and 9 |
| 2022 on | Landsat 8 and 9 |

Landsat 5 and 7 measure NDVI lower than Landsat 8. Over the same soums in the same summer
(2014 and 2020), the gap was 0.037 everywhere, so 0.037 is added to their NDVI
(`LANDSAT_7_TO_8_NDVI` in `src/manul_ml/data/greenness.py`); Landsat 5 reads like
Landsat 7. The release didn't adjust, so its NDVI steps when the satellites change. The
reflectance adjustment of Roy et al. (2016) was tried first and dropped: its fixed
addition to near-infrared turns water and dark ground green.

`uv run python -m manul_ml.data build` uses ours for every year in place of the release's. From 1999 on, the two
agree closely (correlations 0.87 to 0.94, summer by summer). In the Landsat 5 years
(1986-1998) both rest on few scenes, and 8 of the 13 summers correlate below 0.85; 1986-1989
have no value for 12 to 48 soums each.

A summer counts once it is over, from 1 October, because processed scenes arrive a few
weeks late. Files already on disk are skipped, and `--refresh` downloads them again.

**Terms of use.** Landsat data are in the public domain. The U.S. Geological Survey asks
for credit, such as:

> Landsat imagery courtesy of the U.S. Geological Survey

## Set up

1. Download the release (about 5 GB) from the Dryad page in a browser. Dryad blocks
   downloads from scripts, so this step can't be automated.
2. Unzip it, and any zip inside it.
3. From the repository root, run `uv run python -m manul_ml.data fetch /absolute/path/to/the/unzipped/folder`.
   It finds the three files at any depth, checks each against the SHA-256 hash in
   `src/manul_ml/data/release.py`, and copies them into `raw/dryad/`. A file with the
   wrong hash stops the run, so the tables are always built from the published bytes.
4. Run `uv run python -m manul_ml.data nso`. It downloads the NSO tables into `raw/nso/` in about a minute.
5. Run `uv run python -m manul_ml.data weather`. It reads ERA5-Land from Google Earth Engine, which needs a
   Google Cloud project registered for Earth Engine. Set it up once with
   `uv sync --extra weather`,
   `uv run earthengine authenticate` and
   `uv run earthengine set_project PROJECT_ID`. It then writes one file
   per row year into `raw/era5land/`, about 10 seconds each. A plain `uv sync` removes Earth Engine again; the command says how to put it back.
6. Run `uv run python -m manul_ml.data greenness`. It uses the same Earth Engine set-up as step 5 and writes
   one file per summer into `raw/landsat/`, about a minute each, 40 minutes in all. A run
   that stops picks up where it left off.
7. Run `uv run python -m manul_ml.data build`. In a few seconds it writes the first two tables below.
8. Run `uv run python -m manul_ml.data labels`. It writes the dzud labels and their map, `reports/dzud_labels.png`.
9. Run `uv run python -m manul_ml.data features`. It writes the features each forecast may use.
10. Optional: run `uv run python -m manul_ml.backtest`. In about a minute it writes the backtest's
   predictions below and its report, `reports/backtest.md`.
11. Run `uv run python -m manul_ml.forecast train`. In a few seconds it saves the three models (`nov`, `dec`,
   `jan`) in `models/` and writes their weights to `reports/forecast_weights.md`.
12. Run `uv run python -m manul_ml.forecast predict --winter 2027 --issue nov` for this winter's first plan.
   From about 8 December, once `uv run python -m manul_ml.data weather`, `uv run python -m manul_ml.data build`, and
   `uv run python -m manul_ml.data features` have run again, `--issue dec` works too. From about 8 January,
   after `uv run python -m manul_ml.data weather --first 2027 --refresh`, `uv run python -m manul_ml.data build`, and
   `uv run python -m manul_ml.data features`, `--issue jan` works as well.
13. Optional: run `uv run python -m manul_ml.replay --winter 2010` or `--winter 2024` to forecast a past
   winter with a model that only knew the winters before.

To keep the data somewhere else, set the environment variable `MANUL_DATA` to a folder
with the same layout.

The tests in `tests/test_release_data.py`, `tests/test_nso_data.py`,
`tests/test_labels_data.py`, `tests/test_features_data.py` and
`tests/test_training_data.py` check the real data.
They skip until steps 3 to 6 have run, which is why CI shows them as skipped.

## Tables

| File | Rows | Content |
| --- | --- | --- |
| `processed/soum_year.parquet` | 19,662 (339 soums x 1970-2027) | Herds in head and sheep units, MODIS NDVI and weather by grazing range and season (release, to 2024); summer rain/temperature, autumn snow, and December snow/cold from ERA5-Land (1981 on) and Landsat NDVI (1986 on) in place of the release's; deaths, young animals and herder households (NSO) |
| `processed/soums.geoparquet` | 339 | Codes, names in English and Mongolian, area, ecological zone, outline (EPSG:4326) |
| `processed/insurance.parquet` | 335 | Latest NSO IBLI coverage per soum (`asid`, `insurance_year`, `insured_households`, `insured_head`) |
| `processed/dzud_labels.parquet` | 18,984 (339 soums x winters 1971-2026) | Herd in sheep units the December before and after each winter, the loss and its dzud label; the share of the herd that died (`deaths_share`, 2012 on) and its dzud label. The newest winter's labels stay empty until the census after it |
| `processed/features.parquet` | 47,799 (339 soums x winters 1982-2028 x 3 forecasts) | The features each forecast (`nov`, `dec`, `jan`) may use, from numbers published by its issue date (see `src/manul_ml/features.py`). Row 2027's `nov` and `dec` issues are populated once autumn weather lands; `jan` waits for early January's `--refresh` |
| `processed/backtest_predictions.parquet` | 447,696 (3 issues x 4 models across LOWO, LOAO, and 2000-2025 walk-forward CV) | Each soum-winter's risk from a model that never saw its winter, its aimag, or any later winter (see `src/manul_ml/backtest.py`) |
| `processed/risk_by_soum_{winter}_{issue}.parquet` | 339 | One winter's forecast: each soum's risk, rank, whether it is in the flagged fifth, and its top three reasons (`uv run python -m manul_ml.forecast predict`) |
| `processed/replay_{winter}_{issue}.parquet` | 339 | A past winter forecast by a model trained only on the winters before, with what happened: loss, dzud, deaths (`uv run python -m manul_ml.replay`) |

The row counts are from December 2026. Each December's weather download adds a year.

The time rules behind each column, such as which winter a year's weather belongs to, are
in the docstring of `src/manul_ml/data/readers.py`. When each number is published, and
so which forecast may use it, is in `src/manul_ml/availability.py`.

