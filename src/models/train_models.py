"""
Model training and evaluation utilities for the City Temperature
Prediction project (regression task).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def split_features_target(df: pd.DataFrame, target_col: str = "AvgTemperature", test_size: float = 0.2, random_state: int = 42):
    """
    Split a dataframe into train/test feature matrices and target vectors.

    Args:
        df (pd.DataFrame): Input dataframe (already cleaned & encoded).
        target_col (str): Name of the target column.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_decision_tree(X_train, y_train, random_state: int = 42) -> DecisionTreeRegressor:
    """
    Train a Decision Tree regressor with the same hyperparameters used
    during initial experimentation on this dataset.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        random_state (int): Random seed for reproducibility.

    Returns:
        DecisionTreeRegressor: The fitted model.
    """
    model = DecisionTreeRegressor(
        max_depth=50,
        min_samples_split=5,
        min_samples_leaf=5,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 100, random_state: int = 42) -> RandomForestRegressor:
    """
    Train a Random Forest regressor.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        n_estimators (int): Number of trees in the forest.
        random_state (int): Random seed for reproducibility.

    Returns:
        RandomForestRegressor: The fitted model.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_regressor(model, X_test, y_test) -> dict:
    """
    Compute MAE, RMSE, and R² (as a percentage) for a fitted regressor.

    Args:
        model: A fitted scikit-learn regressor.
        X_test: Test feature matrix.
        y_test: True test target values.

    Returns:
        dict: {"mae": ..., "rmse": ..., "r2_percent": ...}
    """
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2_percent = r2_score(y_test, y_pred) * 100

    return {"mae": mae, "rmse": rmse, "r2_percent": r2_percent}
