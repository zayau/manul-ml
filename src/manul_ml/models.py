"""The four forecasts of dzud risk the backtest compares, as sklearn classifiers.

Two baselines a model must beat, each soum's own dzud rate and a
drought-and-snow rule, and two models that learn from every feature, a
logistic regression and gradient-boosted trees.

The backtest trains every forecast with fit(X, y) and reads its risks with
predict_proba(X)[:, 1]. X is a DataFrame with ``asid`` and the forecast's
features. Each forecast uses only the columns it needs.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def labels_as_series(X: pd.DataFrame, y) -> pd.Series:
    """y as 1.0 (dzud) and 0.0 (no dzud), lined up with X's rows.

    y may arrive as a list, a numpy array or a Series with another index.
    """
    return pd.Series(np.asarray(y, dtype=float), index=X.index)


# ClassifierMixin comes first: with BaseEstimator first, sklearn doesn't
# recognise the class as a classifier (is_classifier returns False).
class SoumRate(ClassifierMixin, BaseEstimator):
    """Each soum's share of dzud winters in training, pulled toward the national share.

    A soum with 3 winters and 1 dzud would otherwise get 33%. Counting
    ``prior_winters`` extra winters at the national share (about 12%) pulls a
    short record toward it. A long record barely moves.
    """

    def __init__(self, prior_winters: int = 5):
        # Only store the argument, under the same name: clone() reads it back
        # by that name to build a fresh, untrained copy.
        self.prior_winters = prior_winters

    def fit(self, X: pd.DataFrame, y) -> SoumRate:
        y = labels_as_series(X, y)
        # Names ending in _ are learned in fit. clone() leaves them behind.
        self.classes_ = np.array([0, 1])  # sklearn expects this after fit
        self.national_rate_ = y.mean()
        per_soum = y.groupby(X["asid"]).agg(["sum", "count"])
        dzuds = per_soum["sum"] + self.prior_winters * self.national_rate_
        winters = per_soum["count"] + self.prior_winters
        self.rates_ = dzuds / winters
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # A soum not seen in training, as when a whole aimag is held out,
        # gets the national share.
        risk = X["asid"].map(self.rates_).fillna(self.national_rate_).to_numpy()
        # sklearn's shape: the chance of "no dzud", then of "dzud".
        return np.column_stack([1 - risk, risk])


# Each warning sign: the feature, which side of the line is the warning, and
# the line. The lines are round numbers near the worst fifth of each feature,
# fixed before the backtest ran: 18-24% of January forecasts cross each one.
# Lines tuned on the backtest would make the rule look better than it could
# ever do in a real winter.
WARNING_SIGNS = {
    "summer_rain_pct_normal": ("below", 75),  # a dry summer
    "ndvi_pct_normal": ("below", 85),  # pasture less green than usual
    "herd_pct_10yr_mean": ("above", 130),  # 30% more animals than the 10-year mean
    "autumn_snow_cover_anom": ("above", 10),  # +10 percentage points above normal
}


class DroughtSnowRule(ClassifierMixin, BaseEstimator):
    """Count the warning signs, then look up how often that count meant a dzud.

    It has no settings, so it needs no __init__.
    """

    def points(self, X: pd.DataFrame) -> pd.Series:
        """The number of warning signs in each row of X, from 0 to 4.

        A sign whose feature isn't in X is skipped, so the rule also works
        without the autumn columns. A missing value compares False, so it
        adds no point.
        """
        points = pd.Series(0, index=X.index)
        for feature, (direction, line) in WARNING_SIGNS.items():
            if feature not in X:
                continue
            if direction == "below":
                crossed = X[feature] < line
            else:
                crossed = X[feature] > line
            points += crossed.astype(int)
        return points

    def fit(self, X: pd.DataFrame, y) -> DroughtSnowRule:
        y = labels_as_series(X, y)
        self.classes_ = np.array([0, 1])
        self.national_rate_ = y.mean()
        # The dzud share for each number of signs: all the rule learns.
        self.rates_ = y.groupby(self.points(X)).mean()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # A number of signs never seen in training gets the national share.
        risk = self.points(X).map(self.rates_).fillna(self.national_rate_).to_numpy()
        return np.column_stack([1 - risk, risk])


# A few town soums hold over 1,000 sheep units per km² (14 soums, up to
# 18,331), while the middle half of soum-winters hold 30 to 80. Without the
# log, those few would set the density weight.
LOG_FEATURES = ["herd_su_per_km2"]


def logistic_model(features: list[str]) -> Pipeline:
    """A logistic regression on ``features``: a weighted sum, turned into a risk.

    In a pipeline, fit learns the medians, means and spreads from the
    training rows only. Preparing the whole table first would leak the
    held-out winter into them.
    """
    numbers = [feature for feature in features if feature != "zone"]
    logged = [feature for feature in numbers if feature in LOG_FEATURES]
    plain = [feature for feature in numbers if feature not in LOG_FEATURES]
    # Each kind of column gets its own preparation. Columns not named here,
    # asid above all, are dropped.
    # - Median imputation (without missing indicators): LogisticRegression
    #   refuses NaN. Adding scaled 0/1 missing indicators lets early-1980s
    #   missing NDVI/rain act as a regime dummy and crashes risk if a future
    #   soum has a cloudy summer.
    # - Scaling: the penalty that keeps the weights small treats all features
    #   alike only when they share a scale.
    # - One-hot zone: one 0/1 column per zone. A single number for the zone
    #   would claim the zones are evenly spaced.
    prepare = ColumnTransformer(
        [
            (
                "log",
                make_pipeline(
                    # one-to-one keeps the column names, so the weights can
                    # be read by name.
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ),
                logged,
            ),
            (
                "numbers",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ),
                plain,
            ),
            ("zone", OneHotEncoder(handle_unknown="ignore"), ["zone"]),
        ]
    )
    # The solver settles in about 30 steps on this data; 2000 is headroom.
    return make_pipeline(prepare, LogisticRegression(max_iter=2000))


def boosted_model(features: list[str]) -> Pipeline:
    """Gradient-boosted trees on ``features``.

    Trees can find thresholds and combinations, such as a dry summer that
    only matters when the herd is large. They handle NaN themselves, so
    nothing is filled in.
    """
    # Keep only the features: a tree could otherwise memorise asid.
    # set_output keeps a DataFrame, so the zone stays a category, and
    # verbose_feature_names_out=False keeps the column names plain.
    keep = ColumnTransformer(
        [("features", "passthrough", features)], verbose_feature_names_out=False
    ).set_output(transform="pandas")
    # Small, cautious trees, with settings chosen once. Tuning them on the
    # backtest would make its scores look better than any real forecast.
    trees = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        # Split on the zone as a category, because of its dtype.
        categorical_features="from_dtype",
        # With over 10,000 rows the default sets 10% of the training rows
        # aside to decide when to stop. Off, every row trains, and every run
        # builds the same trees.
        early_stopping=False,
        random_state=0,
    )
    return make_pipeline(keep, trees)


def make_models(features: list[str]) -> dict[str, BaseEstimator]:
    """The four forecasts the backtest compares, fresh and untrained.

    A function, not a constant: each issue needs its own models for its own
    feature list. The two baselines pick their own columns, so only the two
    models take ``features``.
    """
    return {
        "soum_rate": SoumRate(),
        "drought_snow_rule": DroughtSnowRule(),
        "logistic": logistic_model(features),
        "boosted_trees": boosted_model(features),
    }
