"""
End-to-end pipeline function for the City Temperature Prediction project.
Chains data loading, cleaning, encoding, outlier treatment, sanity
filtering, and model training/evaluation, driven by config.yaml.
"""

import os

import joblib

from src.data.load_data import load_data
from src.features.preprocessing import (
    apply_sanity_filters,
    encode_categorical_columns,
    get_column_types,
    impute_missing_values,
    remove_duplicates,
    treat_outliers,
)
from src.models.train_models import (
    evaluate_regressor,
    split_features_target,
    train_decision_tree,
    train_random_forest,
)
from src.utils.config import load_config


def run_pipeline(config: dict = None) -> dict:
    """
    Run the full city temperature prediction pipeline: load, clean,
    encode, treat outliers, filter, train, and evaluate both models.

    Args:
        config (dict, optional): Parsed config. Loads config/config.yaml
                                  if not provided.

    Returns:
        dict: {
            "df": cleaned dataframe,
            "dt_model": fitted DecisionTreeRegressor,
            "dt_metrics": dict of MAE/RMSE/R2,
            "rf_model": fitted RandomForestRegressor,
            "rf_metrics": dict of MAE/RMSE/R2,
        }
    """
    config = config or load_config()

    # 1. Load
    df = load_data(config["data"]["raw_path"])

    # 2. Clean
    df = remove_duplicates(df)
    cat_columns, num_columns = get_column_types(df)
    df = impute_missing_values(df, cat_columns, num_columns)
    df = encode_categorical_columns(df, cat_columns)

    # 3. Outlier treatment (excluding date components, per config)
    exclude_cols = config["preprocessing"]["exclude_from_outlier_treatment"]
    df = treat_outliers(df, num_columns, exclude_cols=exclude_cols)

    # 4. Sanity filters
    df = apply_sanity_filters(df)

    # 5. Save processed data
    processed_path = config["data"]["processed_path"]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)

    # 6. Train / test split
    split_cfg = config["split"]
    X_train, X_test, y_train, y_test = split_features_target(
        df,
        target_col=split_cfg["target_col"],
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
    )

    # 7. Train Decision Tree
    dt_cfg = config["models"]["decision_tree"]
    dt_model = train_decision_tree(X_train, y_train, random_state=dt_cfg["random_state"])
    dt_metrics = evaluate_regressor(dt_model, X_test, y_test)

    # 8. Train Random Forest (on a sample for speed, per config)
    rf_cfg = config["models"]["random_forest"]
    sample_size = rf_cfg["sample_size"]
    df_sample = df.head(sample_size)
    X_train_s, X_test_s, y_train_s, y_test_s = split_features_target(
        df_sample,
        target_col=split_cfg["target_col"],
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
    )
    rf_model = train_random_forest(
        X_train_s, y_train_s,
        n_estimators=rf_cfg["n_estimators"],
        random_state=rf_cfg["random_state"],
    )
    rf_metrics = evaluate_regressor(rf_model, X_test_s, y_test_s)

    # 9. Save the best model (by R²)
    best_model, best_metrics = (
        (dt_model, dt_metrics) if dt_metrics["r2_percent"] >= rf_metrics["r2_percent"] else (rf_model, rf_metrics)
    )
    model_path = config["output"]["model_path"]
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)

    return {
        "df": df,
        "dt_model": dt_model,
        "dt_metrics": dt_metrics,
        "rf_model": rf_model,
        "rf_metrics": rf_metrics,
    }
