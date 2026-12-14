"""Where Manul keeps its data on disk.

Everything lives under ``ml/data`` unless the environment variable
``MANUL_DATA`` names another folder, such as an external drive. That folder
needs the same layout: ``raw/dryad`` for the release files, ``raw/nso`` for
the tables from the National Statistics Office, and ``processed`` for the
tables built from them. Git ignores all of it except a README.
"""

import os
from pathlib import Path

# parents[0] is manul_ml/, parents[1] is src/, so parents[2] is ml/.
ML_ROOT = Path(__file__).resolve().parents[2]

# Set DATA_DIR first: the folders below are built from it when this module is
# imported, so a later change to DATA_DIR would not reach them.
DATA_DIR = Path(os.environ.get("MANUL_DATA", ML_ROOT / "data"))

# The release files, copied in and hash-checked by manul_ml.data.release.fetch.
RAW_DIR = DATA_DIR / "raw" / "dryad"

# Tables from the National Statistics Office of Mongolia (NSO), such as the
# livestock census, deaths and young animals.
NSO_DIR = DATA_DIR / "raw" / "nso"

# Tables built from the release and the NSO's tables, such as soum_year.parquet.
PROCESSED_DIR = DATA_DIR / "processed"

# Figures and reports for people to read, such as the dzud label map. Unlike
# the data, they are committed, so they live in ml/reports, not under DATA_DIR.
REPORTS_DIR = ML_ROOT / "reports"

# Trained models, remade by uv run python -m manul_ml.forecast train. Unpickling runs code, so only
# load files made here, never one from outside.
MODELS_DIR = DATA_DIR / "models"

# ERA5-Land weather per soum, downloaded from Earth Engine by uv run python -m manul_ml.data weather.
ERA5_DIR = DATA_DIR / "raw" / "era5land"

# Landsat greenness per soum, downloaded from Earth Engine by uv run python -m manul_ml.data greenness.
LANDSAT_DIR = DATA_DIR / "raw" / "landsat"
