"""
Data loading utilities for the City Temperature Prediction project.

Dataset: "Daily Temperature of Major Cities" (Kaggle)
https://www.kaggle.com/datasets/sudalairajkumar/daily-temperature-of-major-cities

Note: this dataset uses -99 as a missing-temperature marker rather than a
standard NaN, so we treat it as missing at load time.
"""

import os

import pandas as pd

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "city_temperature.csv")


def load_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Load the city temperature dataset from a CSV file.

    The value -99 is used by this dataset to mark a missing AvgTemperature
    reading, so it's converted to NaN at load time via `na_values`.

    Args:
        path (str): Path to city_temperature.csv. Defaults to
                    data/city_temperature.csv relative to the project root.

    Returns:
        pd.DataFrame: Raw temperature dataframe.

    Raises:
        FileNotFoundError: If the dataset file doesn't exist at the given path,
                            with instructions on how to obtain it.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download it from Kaggle: "
            "https://www.kaggle.com/datasets/sudalairajkumar/daily-temperature-of-major-cities "
            "and place 'city_temperature.csv' inside the 'data/' folder."
        )
    return pd.read_csv(path, na_values=[-99], low_memory=False)
