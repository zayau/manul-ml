"""Command line for the data steps, run as ``python -m manul_ml.data``.

``uv run python -m manul_ml.data fetch FOLDER`` copies and hash-checks the release files,
``uv run python -m manul_ml.data nso`` downloads the NSO's tables into data/raw/nso,
``uv run python -m manul_ml.data build`` writes the tables in data/processed,
``uv run python -m manul_ml.data labels`` writes dzud_labels.parquet there and its map in ml/reports,
``uv run python -m manul_ml.data features`` writes features.parquet in data/processed,
``uv run python -m manul_ml.data weather`` downloads ERA5-Land weather per soum into data/raw/era5land,
and ``uv run python -m manul_ml.data greenness`` downloads Landsat NDVI per soum into data/raw/landsat.
"""

import argparse
from pathlib import Path

from manul_ml.data.build import build, build_features, build_labels
from manul_ml.data.greenness import FIRST_YEAR, download_greenness
from manul_ml.data.nso import NsoError, download, download_bags, download_insurance
from manul_ml.data.release import DOI, ReleaseError, fetch
from manul_ml.data.weather import WeatherError, download_weather


def main(argv: list[str] | None = None) -> None:
    """Parse the command and run it. ``argv`` is for tests; None reads sys.argv."""
    parser = argparse.ArgumentParser(
        prog="uv run python -m manul_ml.data",
        description="Get the release and the NSO's tables, and build Manul's tables.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser(
        "fetch", help=f"copy and hash-check the release files (doi:{DOI})"
    )
    fetch_parser.add_argument(
        "folder", type=Path, help="absolute path of the unzipped Dryad download"
    )
    nso_parser = commands.add_parser(
        "nso", help="download the NSO's soum, bag, and insurance tables"
    )
    nso_parser.add_argument(
        "--bags-only", action="store_true", help="download only the bag-level tables"
    )
    nso_parser.add_argument(
        "--insurance-only",
        action="store_true",
        help="download only the livestock insurance table",
    )
    commands.add_parser("build", help="write soum_year.parquet and soums.geoparquet")
    commands.add_parser(
        "labels", help="write dzud_labels.parquet and the map in ml/reports"
    )
    commands.add_parser(
        "features", help="write features.parquet: one row per soum, winter and forecast"
    )
    weather_parser = commands.add_parser(
        "weather", help="download ERA5-Land weather per soum from Earth Engine"
    )
    weather_parser.add_argument(
        "--first", type=int, default=1981, help="first row year (1981)"
    )
    weather_parser.add_argument(
        "--last", type=int, default=2027, help="last row year (2027)"
    )
    weather_parser.add_argument(
        "--refresh", action="store_true", help="download years that are already on disk"
    )
    greenness_parser = commands.add_parser(
        "greenness", help="download Landsat greenness per soum from Earth Engine"
    )
    greenness_parser.add_argument(
        "--first", type=int, default=FIRST_YEAR, help=f"first summer ({FIRST_YEAR})"
    )
    greenness_parser.add_argument(
        "--last", type=int, default=None, help="last summer (this year)"
    )
    greenness_parser.add_argument(
        "--refresh",
        action="store_true",
        help="download summers that are already on disk",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "fetch":
            written = fetch(args.folder.expanduser())
        elif args.command == "nso":
            if args.bags_only:
                written = download_bags()
            elif args.insurance_only:
                written = download_insurance()
            else:
                written = [*download(), *download_bags(), *download_insurance()]
        elif args.command == "build":
            written = build()
        elif args.command == "labels":
            written = build_labels()
        elif args.command == "weather":
            written = download_weather(args.first, args.last, refresh=args.refresh)
        elif args.command == "greenness":
            written = download_greenness(args.first, args.last, refresh=args.refresh)
        else:  # "features"; argparse has already rejected any other command
            written = build_features()
    except (ReleaseError, NsoError, WeatherError, OSError) as err:
        # One clear line for a mistake the user can fix, not a traceback.
        # OSError covers both a missing file (FileNotFoundError) and a failed
        # connection to the NSO (urllib's URLError, or a timeout).
        parser.exit(1, f"error: {err}\n")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
