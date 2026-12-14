# manul-ml

Open-source soum-level dzud risk forecasting model, feature pipeline, and leakage-guarded backtest for Mongolia's 337 soums across 44 winters (1982 to 2025).

`manul-ml` issues calibrated winter dzud probabilities at three operational checkpoints (**November**, **December**, and **January**) using only data published before each issue date: National Statistics Office (NSO) livestock census counts, ERA5-Land daily temperature and snowpack, and Landsat summer pasture greenness (NDVI).

## Key Results

All models are evaluated strictly out-of-sample with feature availability gates enforced per issue date. Full tables, baselines, and replay analyses are in [`reports/backtest.md`](reports/backtest.md), [`reports/forecast_weights.md`](reports/forecast_weights.md), [`reports/replay_2010.md`](reports/replay_2010.md), and [`reports/replay_2024.md`](reports/replay_2024.md).

### Walk-forward cross-validation (2000 to 2025, 8,618 soum-winters, net loss >=10%, dzud share 15.5%)

| Issue | Model | ROC AUC | Brier | Caught in top 20% |
| --- | --- | ---: | ---: | ---: |
| Nov | Logistic regression | 0.744 | 0.118 | 0.381 |
| Dec | Logistic regression | 0.781 | 0.115 | 0.382 |
| Jan | Logistic regression | 0.793 | 0.113 | 0.398 |
| Jan | Boosted trees | 0.764 | 0.120 | 0.337 |

### Leave-one-winter-out (1982 to 2025, 14,342 soum-winters, net loss >=10%, dzud share 12.0%)

| Issue | Model | ROC AUC | Brier | Caught in top 20% |
| --- | --- | ---: | ---: | ---: |
| Nov | Drought + snow rule (baseline) | 0.553 | 0.100 | 0.309 |
| Nov | Logistic regression | 0.746 | 0.096 | 0.378 |
| Dec | Logistic regression | 0.772 | 0.093 | 0.386 |
| Jan | Logistic regression | 0.785 | 0.092 | 0.392 |
| Jan | Boosted trees | 0.790 | 0.093 | 0.374 |

On the NSO direct-deaths target (deaths >=6%, walk-forward 2012 to 2025, 4,543 soum-winters, dzud share 12.5%), the January logistic model reaches **0.806 ROC AUC** (0.092 Brier, 0.330 caught in top 20%).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python >=3.14 (pinned to 3.15 in `.python-version`).

```bash
# Install dependencies
uv sync

# Run linting and unit tests (no raw data download required)
uv run ruff check .
uv run ruff format --check .
uv run pytest -q --ignore-glob="tests/*_data.py"
```

### Rebuilding the dataset and models

Pre-trained logistic models (`logistic_nov`, `logistic_dec`, `logistic_jan`) are committed in `data/models/`. Raw and processed tables are excluded from git; follow [`data/README.md`](data/README.md) to fetch Dryad, NSO, ERA5-Land, and Landsat inputs and rebuild everything from scratch:

```bash
# Train the three seasonal models and write reports/forecast_weights.md
uv run python -m manul_ml.forecast train

# Generate soum-level risk predictions for a winter and issue checkpoint
uv run python -m manul_ml.forecast predict --winter 2027 --issue nov

# Run the full historical backtest and write reports/backtest.md
uv run python -m manul_ml.backtest

# Replay a historical dzud winter using only prior winters for training
uv run python -m manul_ml.replay --winter 2010
uv run python -m manul_ml.replay --winter 2024
```

## Repository Structure

```text
src/manul_ml/
  availability.py   # Per-issue data availability gates to prevent leakage
  backtest.py       # Leave-one-winter-out and walk-forward evaluation
  data/             # Dryad, NSO, ERA5-Land, and Landsat ingestion + builders
  features.py       # Summer pasture, herd pressure, and winter weather features
  forecast.py       # Training and operational prediction CLI
  labels.py         # Dzud outcome definitions (net loss and direct deaths)
  maps.py           # Soum-level choropleth map generation
  models.py         # Logistic regression and gradient-boosted tree pipelines
  replay.py         # Historical winter replay CLI
  rules.py          # Threshold-based baseline rules
  scores.py         # ROC AUC, Brier score, and top-k capture metrics
  training.py       # Model fitting, calibration, and serialization
data/
  README.md         # Full data provenance, schemas, and rebuild instructions
  models/           # Serialized joblib + metadata JSON for nov, dec, jan
reports/            # Backtest tables, model weights, label map, and replays
tests/              # Unit tests and optional data-integrity tests (*_data.py)
```

## Data Sources and Attribution

This repository builds on open scientific and public datasets. When redistributing outputs derived from these sources, preserve the required attributions below (full details in [`data/README.md`](data/README.md)):

- **Historical livestock & soum boundaries (1970 to 2020)**: Purevjav et al. (2025), *Science*, Dryad release (CC0), [doi:10.5061/dryad.bg79cnpmz](https://doi.org/10.5061/dryad.bg79cnpmz).
- **Livestock census & losses (2011 to present, CC BY 4.0)**: Эх сурвалж: Монгол Улсын Үндэсний Статистикийн Хороо, www.1212.mn / Source: National Statistics Office of Mongolia, www.1212.mn ([data.1212.mn](https://data.1212.mn)).
- **ERA5-Land daily weather**: Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains ([Copernicus licence](https://apps.ecmwf.int/datasets/licences/copernicus/)).
- **Landsat Collection 2 NDVI**: Landsat imagery courtesy of the U.S. Geological Survey (public domain).

## License

MIT License. Copyright (c) 2026 Batzaya Sainbayar. See [`LICENSE`](LICENSE).
