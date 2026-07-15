"""
Data cleaning and preprocessing utilities for the City Temperature
Prediction project: duplicate removal, missing value imputation,
categorical encoding, outlier treatment, and sanity-check filtering.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop exact duplicate rows.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Dataframe with duplicates removed.
    """
    return df.drop_duplicates().copy()


def get_column_types(df: pd.DataFrame) -> tuple:
    """
    Split column names into categorical (non-numeric) and numeric groups.

    Uses pandas' numeric dtype check rather than comparing dtype to
    "object" directly, since newer pandas versions can infer string-like
    columns (e.g. an all-NaN column) as other dtypes.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        tuple: (categorical_columns list, numeric_columns list)
    """
    num_columns = df.select_dtypes(include="number").columns.tolist()
    cat_columns = [col for col in df.columns if col not in num_columns]
    return cat_columns, num_columns


def impute_missing_values(df: pd.DataFrame, cat_columns: list, num_columns: list) -> pd.DataFrame:
    """
    Fill missing values: numeric columns with the column mean, categorical
    columns with the literal string "Unknown".

    Args:
        df (pd.DataFrame): Input dataframe.
        cat_columns (list): Categorical column names.
        num_columns (list): Numeric column names.

    Returns:
        pd.DataFrame: Dataframe with missing values imputed.
    """
    df = df.copy()
    df[num_columns] = df[num_columns].fillna(df[num_columns].mean())
    df[cat_columns] = df[cat_columns].fillna("Unknown")
    return df


def encode_categorical_columns(df: pd.DataFrame, cat_columns: list) -> pd.DataFrame:
    """
    Label-encode categorical columns so they can be used by ML models.

    Note: a separate LabelEncoder is fit per column, since each column has
    its own distinct set of categories.

    Args:
        df (pd.DataFrame): Input dataframe.
        cat_columns (list): Categorical column names to encode.

    Returns:
        pd.DataFrame: Dataframe with the given columns label-encoded.
    """
    df = df.copy()
    for col in cat_columns:
        df[col] = LabelEncoder().fit_transform(df[col])
    return df


def outlier_treatment(df: pd.DataFrame, col: str) -> None:
    """
    Clip outliers in a numeric column to the IQR-based bounds, in place.

    Args:
        df (pd.DataFrame): Input dataframe (modified in place).
        col (str): Column name to treat.
    """
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df[col] = df[col].clip(lower_bound, upper_bound)


def treat_outliers(df: pd.DataFrame, num_columns: list, exclude_cols: list = None) -> pd.DataFrame:
    """
    Apply IQR-based outlier clipping to all numeric columns except the
    excluded ones (e.g. Year/Month/Day, which are date components, not
    continuous measurements with meaningful "outliers").

    Args:
        df (pd.DataFrame): Input dataframe.
        num_columns (list): Numeric column names to consider.
        exclude_cols (list, optional): Columns to skip. Defaults to
                                        ["Year", "Month", "Day"].

    Returns:
        pd.DataFrame: Dataframe with outliers clipped and duplicates
                      re-checked (clipping can create new duplicate rows).
    """
    df = df.copy()
    exclude_cols = exclude_cols or ["Year", "Month", "Day"]
    cols_to_treat = [col for col in num_columns if col not in exclude_cols]

    for col in cols_to_treat:
        outlier_treatment(df, col)

    df = df.drop_duplicates()
    return df


def apply_sanity_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows that fail basic sanity checks:
    - Year before 1900 (likely a data entry error)
    - Day less than 1
    - AvgTemperature <= 0 (catches any remaining -99 sentinel values or
      other invalid readings)

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Filtered dataframe.
    """
    df = df[df["Year"] >= 1900]
    df = df[df["Day"] >= 1]
    df = df[df["AvgTemperature"] > 0]
    return df
