"""Dataset loading, caching, and validation utilities for HousePrice AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"
DEFAULT_RAW_DATA_PATH: Path = RAW_DATA_DIR / "california_housing.csv"

FEATURE_COLUMNS: list[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN: str = "MedHouseVal"
ALL_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]
EXPECTED_OBSERVATIONS: int = 20640
TARGET_UNIT_USD: int = 100_000


def validate_housing_dataframe(df: pd.DataFrame) -> None:
    """Validate that a California Housing DataFrame matches the expected schema.

    Args:
        df: DataFrame containing housing features and target column.

    Raises:
        ValueError: If the DataFrame is empty, missing required columns,
            contains non-numeric types, missing values, or infinite values.
    """
    if df.empty:
        raise ValueError("Housing dataset is empty.")

    missing_cols = [col for col in ALL_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    subset = df[ALL_COLUMNS]
    non_numeric = [
        col for col in ALL_COLUMNS if not pd.api.types.is_numeric_dtype(subset[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    null_counts = subset.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Missing values detected: {cols_with_nulls}")

    if not np.isfinite(subset.to_numpy()).all():
        raise ValueError("Infinite values detected in housing dataset.")


def load_california_housing(
    raw_path: Optional[Path] = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """Load the California Housing dataset, using local CSV cache when available.

    Downloads the dataset programmatically via ``sklearn.datasets.fetch_california_housing``
    if the cache does not exist or ``force_download`` is True, validates the schema,
    and caches the result to ``data/raw/california_housing.csv``.

    Args:
        raw_path: Optional custom path for the cached CSV file.
        force_download: If True, re-download from scikit-learn even if cached.

    Returns:
        Validated DataFrame containing the 8 input features and ``MedHouseVal`` target.
    """
    cache_path = Path(raw_path) if raw_path is not None else DEFAULT_RAW_DATA_PATH

    if cache_path.exists() and not force_download:
        logger.info("Loading cached California Housing dataset from %s", cache_path)
        df = pd.read_csv(cache_path)
        validate_housing_dataframe(df)
        return df

    logger.info("Downloading California Housing dataset via scikit-learn...")
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()

    if TARGET_COLUMN not in df.columns:
        df[TARGET_COLUMN] = dataset.target

    df = df[ALL_COLUMNS]
    validate_housing_dataframe(df)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    logger.info("Cached California Housing dataset (%d rows) to %s", len(df), cache_path)
    return df


def get_feature_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a validated housing DataFrame into feature matrix X and target vector y.

    Args:
        df: Validated housing DataFrame.

    Returns:
        Tuple of ``(X, y)`` where ``X`` has ``FEATURE_COLUMNS`` and ``y`` is ``MedHouseVal``.
    """
    validate_housing_dataframe(df)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
