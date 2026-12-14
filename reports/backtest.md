# Backtest

Written by `uv run python -m manul_ml.backtest` from the last run. Don't edit by hand.

Leave one winter out, 1 January forecasts: 337 soums, 44 winters (1982-2025) and 14,344 soum-winters.

## How to read this page

Every risk on this page comes from a forecast that never saw the soum-winter it
predicts: that winter (or, in the aimag scheme, that aimag) was held out of its
training.

- **rows**: the soum-winters whose label is known.
- **auc**: take a random dzud soum-winter and a random calm one. auc is how
  often the dzud one got the higher risk. 0.5 is a coin toss, 1 is perfect.
- **brier**: the mean of (risk - outcome) squared, with a dzud as 1 and calm as
  0. It checks that the risks are the right size. Lower is better.
- **caught_top20**: if aid each winter goes to the 1 in 5 soums with the
  highest risk, the share of all real dzuds it reaches. Random aid reaches
  about 0.20. The best possible is below 1, because in big dzuds more soums are
  hit than aid can cover.

soum_rate can score below 0.5. Holding out a winter removes that winter's dzuds
from each soum's count, so it predicts a little lower in exactly the winters
that had dzuds.

## Headline: leave one winter out

### Net loss of 10% or more (1982-2025)

| issue | model | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- |
| nov | soum_rate | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| nov | drought_snow_rule | 14342 | 0.120 | 0.553 | 0.100 | 0.309 |
| nov | logistic | 14342 | 0.120 | 0.746 | 0.096 | 0.378 |
| nov | boosted_trees | 14342 | 0.120 | 0.751 | 0.095 | 0.373 |
| dec | soum_rate | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| dec | drought_snow_rule | 14342 | 0.120 | 0.598 | 0.099 | 0.325 |
| dec | logistic | 14342 | 0.120 | 0.772 | 0.093 | 0.386 |
| dec | boosted_trees | 14342 | 0.120 | 0.774 | 0.095 | 0.372 |
| jan | soum_rate | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| jan | drought_snow_rule | 14342 | 0.120 | 0.598 | 0.099 | 0.325 |
| jan | logistic | 14342 | 0.120 | 0.785 | 0.092 | 0.392 |
| jan | boosted_trees | 14342 | 0.120 | 0.790 | 0.093 | 0.374 |

### Deaths of 6% or more (2012-2025)

| issue | model | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- |
| nov | soum_rate | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| nov | drought_snow_rule | 4543 | 0.125 | 0.576 | 0.103 | 0.314 |
| nov | logistic | 4543 | 0.125 | 0.727 | 0.098 | 0.309 |
| nov | boosted_trees | 4543 | 0.125 | 0.750 | 0.100 | 0.316 |
| dec | soum_rate | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| dec | drought_snow_rule | 4543 | 0.125 | 0.643 | 0.101 | 0.336 |
| dec | logistic | 4543 | 0.125 | 0.765 | 0.098 | 0.325 |
| dec | boosted_trees | 4543 | 0.125 | 0.778 | 0.100 | 0.341 |
| jan | soum_rate | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| jan | drought_snow_rule | 4543 | 0.125 | 0.643 | 0.101 | 0.336 |
| jan | logistic | 4543 | 0.125 | 0.814 | 0.091 | 0.329 |
| jan | boosted_trees | 4543 | 0.125 | 0.813 | 0.095 | 0.334 |

## Walk-forward (2000-2025)

### Net loss of 10% or more (1982-2025)

| issue | model | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- |
| nov | soum_rate | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| nov | drought_snow_rule | 8618 | 0.155 | 0.586 | 0.126 | 0.330 |
| nov | logistic | 8618 | 0.155 | 0.744 | 0.118 | 0.381 |
| nov | boosted_trees | 8618 | 0.155 | 0.725 | 0.123 | 0.339 |
| dec | soum_rate | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| dec | drought_snow_rule | 8618 | 0.155 | 0.653 | 0.123 | 0.348 |
| dec | logistic | 8618 | 0.155 | 0.781 | 0.115 | 0.382 |
| dec | boosted_trees | 8618 | 0.155 | 0.745 | 0.122 | 0.354 |
| jan | soum_rate | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| jan | drought_snow_rule | 8618 | 0.155 | 0.653 | 0.123 | 0.348 |
| jan | logistic | 8618 | 0.155 | 0.793 | 0.113 | 0.398 |
| jan | boosted_trees | 8618 | 0.155 | 0.764 | 0.120 | 0.337 |

### Deaths of 6% or more (2012-2025)

| issue | model | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- |
| nov | soum_rate | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| nov | drought_snow_rule | 4543 | 0.125 | 0.588 | 0.104 | 0.314 |
| nov | logistic | 4543 | 0.125 | 0.725 | 0.098 | 0.307 |
| nov | boosted_trees | 4543 | 0.125 | 0.745 | 0.102 | 0.295 |
| dec | soum_rate | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| dec | drought_snow_rule | 4543 | 0.125 | 0.645 | 0.103 | 0.336 |
| dec | logistic | 4543 | 0.125 | 0.762 | 0.098 | 0.320 |
| dec | boosted_trees | 4543 | 0.125 | 0.771 | 0.102 | 0.320 |
| jan | soum_rate | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| jan | drought_snow_rule | 4543 | 0.125 | 0.645 | 0.103 | 0.336 |
| jan | logistic | 4543 | 0.125 | 0.806 | 0.092 | 0.330 |
| jan | boosted_trees | 4543 | 0.125 | 0.803 | 0.098 | 0.322 |

## How much of it is the winter?

How much of the auc comes from knowing how bad each winter was? Here each
forecast's risks are rescaled so that every winter's mean risk equals that
winter's real dzud share. The order within each winter stays the same, so the
gap between the two columns is the part of the error that is about the winter
itself, which no forecast here knows in advance.

Leave one winter out, 1 January forecasts, scored on net loss.

| model | auc | auc_knowing_severity |
| --- | --- | --- |
| soum_rate | 0.434 | 0.830 |
| drought_snow_rule | 0.598 | 0.858 |
| logistic | 0.785 | 0.881 |
| boosted_trees | 0.790 | 0.871 |

## Every score

In the aimag scheme, each aimag is predicted by a forecast trained on the other
aimags, but on the same winters. It sees how bad each winter was next door, so
it scores too high. Leave one winter out tests all 44 winters; walk_forward
tests 2000-2025 training strictly on earlier winters.

| scheme | issue | model | label | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| winter | nov | soum_rate | dzud | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| winter | nov | soum_rate | dzud_deaths | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| winter | nov | drought_snow_rule | dzud | 14342 | 0.120 | 0.553 | 0.100 | 0.309 |
| winter | nov | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.576 | 0.103 | 0.314 |
| winter | nov | logistic | dzud | 14342 | 0.120 | 0.746 | 0.096 | 0.378 |
| winter | nov | logistic | dzud_deaths | 4543 | 0.125 | 0.727 | 0.098 | 0.309 |
| winter | nov | boosted_trees | dzud | 14342 | 0.120 | 0.751 | 0.095 | 0.373 |
| winter | nov | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.750 | 0.100 | 0.316 |
| winter | dec | soum_rate | dzud | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| winter | dec | soum_rate | dzud_deaths | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| winter | dec | drought_snow_rule | dzud | 14342 | 0.120 | 0.598 | 0.099 | 0.325 |
| winter | dec | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.643 | 0.101 | 0.336 |
| winter | dec | logistic | dzud | 14342 | 0.120 | 0.772 | 0.093 | 0.386 |
| winter | dec | logistic | dzud_deaths | 4543 | 0.125 | 0.765 | 0.098 | 0.325 |
| winter | dec | boosted_trees | dzud | 14342 | 0.120 | 0.774 | 0.095 | 0.372 |
| winter | dec | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.778 | 0.100 | 0.341 |
| winter | jan | soum_rate | dzud | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| winter | jan | soum_rate | dzud_deaths | 4543 | 0.125 | 0.441 | 0.111 | 0.170 |
| winter | jan | drought_snow_rule | dzud | 14342 | 0.120 | 0.598 | 0.099 | 0.325 |
| winter | jan | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.643 | 0.101 | 0.336 |
| winter | jan | logistic | dzud | 14342 | 0.120 | 0.785 | 0.092 | 0.392 |
| winter | jan | logistic | dzud_deaths | 4543 | 0.125 | 0.814 | 0.091 | 0.329 |
| winter | jan | boosted_trees | dzud | 14342 | 0.120 | 0.790 | 0.093 | 0.374 |
| winter | jan | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.813 | 0.095 | 0.334 |
| walk_forward | nov | soum_rate | dzud | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| walk_forward | nov | soum_rate | dzud_deaths | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| walk_forward | nov | drought_snow_rule | dzud | 8618 | 0.155 | 0.586 | 0.126 | 0.330 |
| walk_forward | nov | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.588 | 0.104 | 0.314 |
| walk_forward | nov | logistic | dzud | 8618 | 0.155 | 0.744 | 0.118 | 0.381 |
| walk_forward | nov | logistic | dzud_deaths | 4543 | 0.125 | 0.725 | 0.098 | 0.307 |
| walk_forward | nov | boosted_trees | dzud | 8618 | 0.155 | 0.725 | 0.123 | 0.339 |
| walk_forward | nov | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.745 | 0.102 | 0.295 |
| walk_forward | dec | soum_rate | dzud | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| walk_forward | dec | soum_rate | dzud_deaths | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| walk_forward | dec | drought_snow_rule | dzud | 8618 | 0.155 | 0.653 | 0.123 | 0.348 |
| walk_forward | dec | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.645 | 0.103 | 0.336 |
| walk_forward | dec | logistic | dzud | 8618 | 0.155 | 0.781 | 0.115 | 0.382 |
| walk_forward | dec | logistic | dzud_deaths | 4543 | 0.125 | 0.762 | 0.098 | 0.320 |
| walk_forward | dec | boosted_trees | dzud | 8618 | 0.155 | 0.745 | 0.122 | 0.354 |
| walk_forward | dec | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.771 | 0.102 | 0.320 |
| walk_forward | jan | soum_rate | dzud | 8618 | 0.155 | 0.439 | 0.138 | 0.193 |
| walk_forward | jan | soum_rate | dzud_deaths | 4543 | 0.125 | 0.484 | 0.111 | 0.186 |
| walk_forward | jan | drought_snow_rule | dzud | 8618 | 0.155 | 0.653 | 0.123 | 0.348 |
| walk_forward | jan | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.645 | 0.103 | 0.336 |
| walk_forward | jan | logistic | dzud | 8618 | 0.155 | 0.793 | 0.113 | 0.398 |
| walk_forward | jan | logistic | dzud_deaths | 4543 | 0.125 | 0.806 | 0.092 | 0.330 |
| walk_forward | jan | boosted_trees | dzud | 8618 | 0.155 | 0.764 | 0.120 | 0.337 |
| walk_forward | jan | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.803 | 0.098 | 0.322 |
| aimag | nov | soum_rate | dzud | 14342 | 0.120 | 0.426 | 0.106 | 0.126 |
| aimag | nov | soum_rate | dzud_deaths | 4543 | 0.125 | 0.496 | 0.109 | 0.134 |
| aimag | nov | drought_snow_rule | dzud | 14342 | 0.120 | 0.633 | 0.099 | 0.276 |
| aimag | nov | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.666 | 0.102 | 0.311 |
| aimag | nov | logistic | dzud | 14342 | 0.120 | 0.759 | 0.094 | 0.370 |
| aimag | nov | logistic | dzud_deaths | 4543 | 0.125 | 0.737 | 0.097 | 0.306 |
| aimag | nov | boosted_trees | dzud | 14342 | 0.120 | 0.784 | 0.091 | 0.367 |
| aimag | nov | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.777 | 0.097 | 0.313 |
| aimag | dec | soum_rate | dzud | 14342 | 0.120 | 0.426 | 0.106 | 0.126 |
| aimag | dec | soum_rate | dzud_deaths | 4543 | 0.125 | 0.496 | 0.109 | 0.134 |
| aimag | dec | drought_snow_rule | dzud | 14342 | 0.120 | 0.660 | 0.097 | 0.303 |
| aimag | dec | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.711 | 0.100 | 0.327 |
| aimag | dec | logistic | dzud | 14342 | 0.120 | 0.784 | 0.092 | 0.388 |
| aimag | dec | logistic | dzud_deaths | 4543 | 0.125 | 0.775 | 0.096 | 0.332 |
| aimag | dec | boosted_trees | dzud | 14342 | 0.120 | 0.811 | 0.088 | 0.388 |
| aimag | dec | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.809 | 0.094 | 0.339 |
| aimag | jan | soum_rate | dzud | 14342 | 0.120 | 0.426 | 0.106 | 0.126 |
| aimag | jan | soum_rate | dzud_deaths | 4543 | 0.125 | 0.496 | 0.109 | 0.134 |
| aimag | jan | drought_snow_rule | dzud | 14342 | 0.120 | 0.660 | 0.097 | 0.303 |
| aimag | jan | drought_snow_rule | dzud_deaths | 4543 | 0.125 | 0.711 | 0.100 | 0.327 |
| aimag | jan | logistic | dzud | 14342 | 0.120 | 0.797 | 0.090 | 0.390 |
| aimag | jan | logistic | dzud_deaths | 4543 | 0.125 | 0.822 | 0.090 | 0.346 |
| aimag | jan | boosted_trees | dzud | 14342 | 0.120 | 0.830 | 0.084 | 0.391 |
| aimag | jan | boosted_trees | dzud_deaths | 4543 | 0.125 | 0.845 | 0.087 | 0.359 |

## Winter by winter

Leave one winter out, 1 January forecasts, scored on net loss. auc and caught_top20 are empty in a winter with no dzud.

| winter | soums | dzud_share | logistic mean_risk | logistic auc | logistic caught_top20 | boosted_trees mean_risk | boosted_trees auc | boosted_trees caught_top20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1982 | 307 | 0.04 | 0.07 | 0.47 | 0.18 | 0.11 | 0.82 | 0.64 |
| 1983 | 310 | 0.14 | 0.06 | 0.66 | 0.35 | 0.08 | 0.66 | 0.26 |
| 1984 | 310 | 0.14 | 0.07 | 0.70 | 0.38 | 0.08 | 0.59 | 0.29 |
| 1985 | 311 | 0.06 | 0.07 | 0.60 | 0.25 | 0.09 | 0.59 | 0.35 |
| 1986 | 315 | 0.02 | 0.09 | 0.58 | 0.43 | 0.03 | 0.67 | 0.43 |
| 1987 | 316 | 0.03 | 0.12 | 0.68 | 0.67 | 0.05 | 0.55 | 0.33 |
| 1988 | 317 | 0.03 | 0.11 | 0.86 | 0.82 | 0.02 | 0.69 | 0.45 |
| 1989 | 319 | 0.00 | 0.07 |  |  | 0.02 |  |  |
| 1990 | 319 | 0.03 | 0.08 | 0.89 | 0.75 | 0.06 | 0.92 | 0.88 |
| 1991 | 319 | 0.13 | 0.04 | 0.75 | 0.44 | 0.03 | 0.74 | 0.47 |
| 1992 | 319 | 0.10 | 0.07 | 0.53 | 0.19 | 0.06 | 0.57 | 0.26 |
| 1993 | 316 | 0.20 | 0.20 | 0.61 | 0.31 | 0.23 | 0.58 | 0.25 |
| 1994 | 315 | 0.01 | 0.05 | 0.64 | 0.25 | 0.04 | 0.60 | 0.50 |
| 1995 | 326 | 0.03 | 0.04 | 0.74 | 0.36 | 0.03 | 0.76 | 0.45 |
| 1996 | 327 | 0.05 | 0.05 | 0.59 | 0.27 | 0.03 | 0.55 | 0.13 |
| 1997 | 326 | 0.04 | 0.20 | 0.86 | 0.77 | 0.21 | 0.74 | 0.54 |
| 1998 | 326 | 0.07 | 0.08 | 0.70 | 0.41 | 0.10 | 0.80 | 0.64 |
| 1999 | 326 | 0.10 | 0.09 | 0.71 | 0.38 | 0.08 | 0.68 | 0.38 |
| 2000 | 326 | 0.44 | 0.14 | 0.85 | 0.41 | 0.15 | 0.80 | 0.37 |
| 2001 | 327 | 0.60 | 0.29 | 0.56 | 0.25 | 0.37 | 0.57 | 0.22 |
| 2002 | 326 | 0.34 | 0.23 | 0.77 | 0.41 | 0.20 | 0.72 | 0.38 |
| 2003 | 325 | 0.19 | 0.36 | 0.86 | 0.58 | 0.22 | 0.83 | 0.58 |
| 2004 | 327 | 0.04 | 0.11 | 0.82 | 0.64 | 0.10 | 0.88 | 0.64 |
| 2005 | 327 | 0.04 | 0.16 | 0.84 | 0.69 | 0.12 | 0.83 | 0.77 |
| 2006 | 326 | 0.05 | 0.10 | 0.97 | 1.00 | 0.09 | 0.95 | 0.94 |
| 2007 | 326 | 0.01 | 0.07 | 0.72 | 0.67 | 0.05 | 0.65 | 0.67 |
| 2008 | 327 | 0.15 | 0.14 | 0.87 | 0.63 | 0.12 | 0.80 | 0.49 |
| 2009 | 327 | 0.16 | 0.11 | 0.87 | 0.62 | 0.13 | 0.89 | 0.71 |
| 2010 | 328 | 0.70 | 0.20 | 0.81 | 0.28 | 0.20 | 0.79 | 0.28 |
| 2011 | 328 | 0.02 | 0.14 | 0.82 | 0.80 | 0.16 | 0.70 | 0.60 |
| 2012 | 327 | 0.01 | 0.04 | 0.46 | 0.00 | 0.04 | 0.35 | 0.00 |
| 2013 | 336 | 0.01 | 0.10 | 0.66 | 0.00 | 0.10 | 0.59 | 0.00 |
| 2014 | 336 | 0.01 | 0.06 | 0.69 | 0.33 | 0.07 | 0.63 | 0.00 |
| 2015 | 337 | 0.00 | 0.06 | 0.75 | 0.00 | 0.06 | 0.48 | 0.00 |
| 2016 | 337 | 0.02 | 0.15 | 0.76 | 0.71 | 0.13 | 0.76 | 0.71 |
| 2017 | 337 | 0.04 | 0.11 | 0.76 | 0.50 | 0.09 | 0.67 | 0.29 |
| 2018 | 336 | 0.12 | 0.23 | 0.84 | 0.64 | 0.20 | 0.78 | 0.45 |
| 2019 | 336 | 0.01 | 0.11 | 0.79 | 0.67 | 0.11 | 0.82 | 0.67 |
| 2020 | 336 | 0.21 | 0.11 | 0.73 | 0.31 | 0.12 | 0.72 | 0.40 |
| 2021 | 336 | 0.18 | 0.16 | 0.92 | 0.74 | 0.15 | 0.92 | 0.74 |
| 2022 | 336 | 0.01 | 0.06 | 0.40 | 0.20 | 0.07 | 0.44 | 0.40 |
| 2023 | 336 | 0.30 | 0.21 | 0.70 | 0.28 | 0.29 | 0.75 | 0.32 |
| 2024 | 336 | 0.30 | 0.29 | 0.61 | 0.25 | 0.32 | 0.51 | 0.16 |
| 2025 | 336 | 0.09 | 0.08 | 0.69 | 0.32 | 0.09 | 0.71 | 0.35 |

## Calibration

Leave one winter out, 1 January forecasts, scored on net loss. Soums grouped by risk. If the risks are the right size, mean_risk is close to dzud_share in every row.

### logistic

| risk | rows | mean_risk | dzud_share |
| --- | --- | --- | --- |
| (-0.001, 0.05] | 4977 | 0.026 | 0.026 |
| (0.05, 0.1] | 3929 | 0.072 | 0.078 |
| (0.1, 0.2] | 2787 | 0.142 | 0.135 |
| (0.2, 0.4] | 1897 | 0.280 | 0.298 |
| (0.4, 1.0] | 752 | 0.541 | 0.463 |

### boosted_trees

| risk | rows | mean_risk | dzud_share |
| --- | --- | --- | --- |
| (-0.001, 0.05] | 6739 | 0.023 | 0.034 |
| (0.05, 0.1] | 2835 | 0.072 | 0.090 |
| (0.1, 0.2] | 2269 | 0.142 | 0.150 |
| (0.2, 0.4] | 1459 | 0.283 | 0.294 |
| (0.4, 1.0] | 1040 | 0.552 | 0.456 |

## The herd floor

Soum-winters whose herd before the winter was under 10,000 sheep units
are left out of training and scoring (training.MIN_HERD_SU). This compares the
scores with and without that floor.

Leave one winter out, 1 January forecasts, scored on net loss.

| floor | model | rows | dzud_share | auc | brier | caught_top20 |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 SU | soum_rate | 14342 | 0.120 | 0.434 | 0.108 | 0.194 |
| 10,000 SU | drought_snow_rule | 14342 | 0.120 | 0.598 | 0.099 | 0.325 |
| 10,000 SU | logistic | 14342 | 0.120 | 0.785 | 0.092 | 0.392 |
| 10,000 SU | boosted_trees | 14342 | 0.120 | 0.790 | 0.093 | 0.374 |
| none | soum_rate | 14394 | 0.120 | 0.434 | 0.108 | 0.196 |
| none | drought_snow_rule | 14394 | 0.120 | 0.599 | 0.099 | 0.326 |
| none | logistic | 14394 | 0.120 | 0.785 | 0.092 | 0.392 |
| none | boosted_trees | 14394 | 0.120 | 0.789 | 0.093 | 0.376 |
