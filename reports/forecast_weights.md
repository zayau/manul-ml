# Forecast weights

Written by `uv run python -m manul_ml.forecast train`. Don't edit by hand.

## How to read this page

The forecast is a logistic regression: it multiplies each input by its weight,
adds them up and turns the sum into a risk.

- **weight**: positive raises the risk, negative lowers it. The table is
  sorted by size, biggest first, either sign.
- **odds_multiplier**: e to the power of the weight. For a number, it is what
  one standard deviation more does to the odds of a dzud: 2.0 doubles them,
  0.5 halves them. The numbers are scaled to a standard deviation of 1 before
  they are weighed, so their weights can be compared with each other.

### Read with care

- **Zones** are 1 for the soum's zone and 0 for the others, not scaled. All
  five have a weight, so they are compared with each other, not with "no
  zone". To compare two zones, take the difference of their weights. Static
  zones are excluded from each soum's top three reasons so explanations focus
  on seasonal drivers.

## Issued nov

Trained on 14,342 soum-winters, 1982-2025, 12.0% of them dzuds.

| input | weight | odds_multiplier |
| --- | --- | --- |
| zone: Mountain taiga belt | -1.07 | 0.34 |
| ndvi_pct_normal | -0.66 | 0.51 |
| zone: Forest steppe zone | -0.57 | 0.57 |
| summer_rain_pct_normal | -0.52 | 0.60 |
| zone: Steppe zone | -0.39 | 0.68 |
| herd_pct_10yr_mean | 0.31 | 1.37 |
| log herd_su_per_km2 | 0.19 | 1.22 |
| zone: Desert zone | 0.18 | 1.20 |
| summer_temp_c | -0.08 | 0.93 |
| zone: Semi desert steppe zone | -0.06 | 0.94 |

## Issued dec

Trained on 14,342 soum-winters, 1982-2025, 12.0% of them dzuds.

| input | weight | odds_multiplier |
| --- | --- | --- |
| zone: Mountain taiga belt | -1.16 | 0.31 |
| ndvi_pct_normal | -0.66 | 0.52 |
| zone: Forest steppe zone | -0.61 | 0.54 |
| summer_rain_pct_normal | -0.55 | 0.58 |
| autumn_snow_cover_anom | 0.49 | 1.63 |
| zone: Steppe zone | -0.39 | 0.68 |
| herd_pct_10yr_mean | 0.30 | 1.36 |
| zone: Desert zone | 0.21 | 1.23 |
| log herd_su_per_km2 | 0.20 | 1.22 |
| summer_temp_c | -0.07 | 0.93 |
| zone: Semi desert steppe zone | -0.03 | 0.97 |

## Issued jan

Trained on 14,342 soum-winters, 1982-2025, 12.0% of them dzuds.

| input | weight | odds_multiplier |
| --- | --- | --- |
| zone: Mountain taiga belt | -1.26 | 0.28 |
| ndvi_pct_normal | -0.66 | 0.52 |
| zone: Forest steppe zone | -0.63 | 0.53 |
| summer_rain_pct_normal | -0.51 | 0.60 |
| zone: Steppe zone | -0.40 | 0.67 |
| autumn_snow_cover_anom | 0.34 | 1.41 |
| herd_pct_10yr_mean | 0.31 | 1.37 |
| zone: Desert zone | 0.25 | 1.28 |
| dec_days_below_minus30_anom | 0.24 | 1.28 |
| dec_snowfall_anom | 0.20 | 1.22 |
| log herd_su_per_km2 | 0.19 | 1.21 |
| dec_snow_cover_anom | 0.10 | 1.11 |
| summer_temp_c | -0.08 | 0.92 |
| zone: Semi desert steppe zone | -0.00 | 1.00 |
