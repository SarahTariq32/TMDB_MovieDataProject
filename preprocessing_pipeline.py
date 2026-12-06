"""Reusable, leak-free data cleaning and preprocessing pipeline for TMDB movies.

Designed by Person 2 (Data Understanding & Preprocessing) so that:
- Person 3 receives cleaned, unscaled data (zeros converted to NaN) for accurate
  EDA, skewness analysis, and IQR outlier inspection in original units.
- Person 4 and Person 5 can split the modeling dataset 80/20 FIRST and then fit
  `build_preprocessing_pipeline()` strictly on `X_train` before transforming
  `X_test` (zero data leakage, compliant with Rule 4 and Brief Section 10).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Project-wide schema constants (aligned with Person 1's tmdb_movies.csv)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "revenue_usd"

# TMDB uses 0 to denote unknown budget, revenue, and runtime (Brief Section 5A)
ZERO_AS_MISSING_COLUMNS = ["budget_usd", "revenue_usd", "runtime_minutes"]

# Columns excluded from ordinary numeric/OHE modeling inputs
IDENTIFIER_COLUMNS = ["tmdb_id", "title", "release_date"]
CONSTANT_COLUMNS = ["adult"]  # 100% False in the collected snapshot (zero variance)
POST_RELEASE_LEAKAGE_COLUMNS = ["popularity", "vote_average", "vote_count"]
HIGH_CARDINALITY_MULTI_COLUMNS = ["directors", "top_cast"]

# Pre-release modeling input feature groups
NUMERIC_FEATURES = [
    "budget_usd",
    "runtime_minutes",
    "production_company_count",
    "release_year",
    "release_month",
]
BOOLEAN_FEATURES = ["in_collection"]
SINGLE_CATEGORICAL_FEATURES = ["original_language"]
GENRE_FEATURE = ["genres"]
COUNTRY_FEATURE = ["production_countries"]

MODEL_INPUT_FEATURES = (
    NUMERIC_FEATURES
    + BOOLEAN_FEATURES
    + SINGLE_CATEGORICAL_FEATURES
    + GENRE_FEATURE
    + COUNTRY_FEATURE
)

# Selected input features for the controlled ~5% artificial missingness dataset
# (Target `revenue_usd` and identifiers are strictly excluded.)
ARTIFICIAL_MISSING_FEATURES = [
    "budget_usd",
    "runtime_minutes",
    "production_company_count",
    "original_language",
    "genres",
    "production_countries",
]


# ---------------------------------------------------------------------------
# Data loading, cleaning, and controlled missingness utilities
# ---------------------------------------------------------------------------
def load_raw_movies(csv_path: str | Path) -> pd.DataFrame:
    """Load Person 1's raw CSV without turning valid ISO codes (e.g. 'NA') into NaN."""
    df = pd.read_csv(
        csv_path,
        parse_dates=["release_date"],
        keep_default_na=False,
        na_values=[""],
    )
    return df


def replace_tmdb_zeros_with_nan(
    df: pd.DataFrame,
    columns: Sequence[str] = ZERO_AS_MISSING_COLUMNS,
) -> pd.DataFrame:
    """Return a copy where TMDB placeholder zeros (0) are replaced with NaN."""
    cleaned = df.copy()
    for col in columns:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")
            cleaned.loc[cleaned[col] == 0, col] = np.nan
    return cleaned


def filter_missing_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Exclude rows whose target value is missing and return (modeling_df, n_excluded)."""
    valid_mask = df[target_col].notna()
    n_excluded = int((~valid_mask).sum())
    modeling_df = df.loc[valid_mask].copy().reset_index(drop=True)
    return modeling_df, n_excluded


def introduce_artificial_missingness(
    df: pd.DataFrame,
    columns: Sequence[str] = ARTIFICIAL_MISSING_FEATURES,
    rate: float = 0.05,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject ~`rate` artificial NaNs into selected non-null input feature cells only.

    Never modifies the target column or identifier columns.
    Returns `(corrupted_df, injection_report_df)`.
    """
    if TARGET_COLUMN in columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' must never receive artificial missingness.")

    rng = np.random.default_rng(random_state)
    corrupted = df.copy()
    report_rows = []

    for col in columns:
        if col not in corrupted.columns:
            continue
        # Ensure nullable dtype so np.nan can be placed in integer or string columns
        if pd.api.types.is_integer_dtype(corrupted[col].dtype):
            corrupted[col] = corrupted[col].astype("float64")
        elif pd.api.types.is_string_dtype(corrupted[col].dtype):
            corrupted[col] = corrupted[col].astype("object")

        original_missing = int(corrupted[col].isna().sum())
        non_null_indices = corrupted.index[corrupted[col].notna()].to_numpy()
        n_inject = int(round(len(non_null_indices) * rate))
        chosen = rng.choice(non_null_indices, size=n_inject, replace=False)
        corrupted.loc[chosen, col] = np.nan
        after_missing = int(corrupted[col].isna().sum())

        report_rows.append(
            {
                "column": col,
                "original_missing": original_missing,
                "eligible_non_null": len(non_null_indices),
                "artificially_injected": n_inject,
                "injected_pct_of_eligible": round(100.0 * n_inject / len(non_null_indices), 2),
                "total_missing_after": after_missing,
                "total_missing_pct": round(100.0 * after_missing / len(corrupted), 2),
            }
        )

    report_df = pd.DataFrame(report_rows)
    return corrupted, report_df


# ---------------------------------------------------------------------------
# Leak-free custom scikit-learn transformers
# ---------------------------------------------------------------------------
def _to_clean_str_series(X) -> pd.Series:
    """Convert a 1-column DataFrame, Series, or ndarray to an object Series with None for missing."""
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError(f"Expected 1 column, got {X.shape[1]}")
        s = X.iloc[:, 0]
    elif isinstance(X, pd.Series):
        s = X
    else:
        arr = np.asarray(X)
        if arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError(f"Expected 1 column, got {arr.shape[1]}")
            arr = arr[:, 0]
        s = pd.Series(arr)

    cleaned = []
    for val in s:
        if val is None or pd.isna(val):
            cleaned.append(None)
        else:
            text = str(val).strip()
            cleaned.append(text if text else None)
    return pd.Series(cleaned, dtype="object")


class ObjectNaNormalizer(BaseEstimator, TransformerMixin):
    """Normalize pandas StringDtype / pd.NA values to object dtype with np.nan.

    Prevents compatibility issues between pandas 3.0 StringDtype (`pd.NA`) and
    scikit-learn's `SimpleImputer` / `OneHotEncoder`.
    """

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            out = pd.DataFrame(index=X.index)
            for col in X.columns:
                out[col] = X[col].astype("object").where(X[col].notna(), np.nan)
            return out.to_numpy(dtype=object)
        arr = np.asarray(X, dtype=object)
        mask = pd.isna(arr)
        arr = arr.copy()
        arr[mask] = np.nan
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([], dtype=object)


class BooleanToIntTransformer(BaseEstimator, TransformerMixin):
    """Impute missing booleans with the training mode and cast to 0.0 / 1.0."""

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(
            X.columns if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(df.shape[1])],
            dtype=object,
        )
        self.modes_ = []
        for i in range(df.shape[1]):
            col = df.iloc[:, i].dropna()
            mode_val = bool(col.mode().iloc[0]) if len(col) > 0 else False
            self.modes_.append(mode_val)
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        cols = []
        for i in range(df.shape[1]):
            series = df.iloc[:, i]
            filled = [
                self.modes_[i] if (val is None or pd.isna(val)) else (
                    val if isinstance(val, (bool, np.bool_))
                    else str(val).strip().lower() in ("true", "1", "yes")
                )
                for val in series
            ]
            cols.append(np.asarray(filled, dtype=np.float64))
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class MultiValueBinarizer(BaseEstimator, TransformerMixin):
    """Leak-free multi-hot encoder for pipe-separated categorical fields.

    During `fit` (training set only):
    - Learns the most frequent non-null multi-value entry (or token) for imputation.
    - Learns the vocabulary of tokens with frequency >= `min_frequency`.

    During `transform`:
    - Imputes missing entries with the learned training mode.
    - Emits one binary indicator column per kept token (`{prefix}_{token}`),
      plus an optional `{prefix}_other` flag when rare/unseen tokens appear.
    """

    def __init__(
        self,
        sep: str = "|",
        min_frequency: int = 1,
        prefix: str = "cat",
        include_other: bool = False,
    ):
        self.sep = sep
        self.min_frequency = min_frequency
        self.prefix = prefix
        self.include_other = include_other

    def _split(self, text: str | None) -> list[str]:
        if not text:
            return []
        return [tok.strip() for tok in text.split(self.sep) if tok.strip()]

    def fit(self, X, y=None):
        series = _to_clean_str_series(X)
        counts: Counter[str] = Counter()
        for val in series.dropna():
            for tok in set(self._split(val)):
                counts[tok] += 1

        self.token_counts_ = dict(counts)
        self.mode_token_ = counts.most_common(1)[0][0] if counts else "Unknown"
        self.classes_ = sorted(
            tok for tok, cnt in counts.items() if cnt >= self.min_frequency
        )
        self._class_to_idx = {tok: idx for idx, tok in enumerate(self.classes_)}
        return self

    def transform(self, X):
        series = _to_clean_str_series(X)
        n_rows = len(series)
        n_cols = len(self.classes_) + (1 if self.include_other else 0)
        mat = np.zeros((n_rows, n_cols), dtype=np.float64)

        for row_idx, val in enumerate(series):
            tokens = self._split(val) if val is not None else [self.mode_token_]
            has_other = False
            for tok in tokens:
                col_idx = self._class_to_idx.get(tok)
                if col_idx is not None:
                    mat[row_idx, col_idx] = 1.0
                else:
                    has_other = True
            if self.include_other and has_other:
                mat[row_idx, -1] = 1.0
        return mat

    def get_feature_names_out(self, input_features=None):
        names = [
            f"{self.prefix}_{tok.lower().replace(' ', '_')}"
            for tok in self.classes_
        ]
        if self.include_other:
            names.append(f"{self.prefix}_other")
        return np.asarray(names, dtype=object)


# ---------------------------------------------------------------------------
# Full scikit-learn preprocessing pipeline builder
# ---------------------------------------------------------------------------
def build_preprocessing_pipeline(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    boolean_features: Sequence[str] = BOOLEAN_FEATURES,
    single_cat_features: Sequence[str] = SINGLE_CATEGORICAL_FEATURES,
    genre_feature: Sequence[str] = GENRE_FEATURE,
    country_feature: Sequence[str] = COUNTRY_FEATURE,
    scaler: str = "standard",
    min_lang_frequency: int = 10,
    min_country_frequency: int = 20,
) -> Pipeline:
    """Build an unfitted, leak-free preprocessing Pipeline.

    Parameters
    ----------
    scaler : {'standard', 'minmax'}
        Numerical scaling strategy. Defaults to `'standard'` (StandardScaler),
        which handles wide-range financial features and genuine blockbuster
        extremes better than MinMaxScaler.
    min_lang_frequency : int
        Minimum training-set occurrences for an `original_language` code to get
        its own one-hot column; rarer languages are grouped into infrequent.
    min_country_frequency : int
        Minimum training-set occurrences for a `production_countries` ISO code
        to get its own multi-hot column; rarer countries roll into `country_other`.
    """
    if scaler == "standard":
        num_scaler = StandardScaler()
    elif scaler == "minmax":
        num_scaler = MinMaxScaler()
    else:
        raise ValueError("scaler must be 'standard' or 'minmax'")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", num_scaler),
        ]
    )

    single_cat_pipe = Pipeline(
        steps=[
            ("normalizer", ObjectNaNormalizer()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_lang_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_features)),
            ("bool", BooleanToIntTransformer(), list(boolean_features)),
            ("lang", single_cat_pipe, list(single_cat_features)),
            (
                "genres",
                MultiValueBinarizer(
                    sep="|",
                    min_frequency=1,
                    prefix="genre",
                    include_other=False,
                ),
                list(genre_feature),
            ),
            (
                "countries",
                MultiValueBinarizer(
                    sep="|",
                    min_frequency=min_country_frequency,
                    prefix="country",
                    include_other=True,
                ),
                list(country_feature),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])


def transform_to_dataframe(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,
    index: Iterable | None = None,
) -> pd.DataFrame:
    """Apply a fitted preprocessing pipeline and return a labeled DataFrame."""
    arr = fitted_pipeline.transform(X)
    cols = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    return pd.DataFrame(arr, columns=cols, index=index if index is not None else X.index)
