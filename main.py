"""
Entry point for the City Temperature Prediction project.

Run with:
    python main.py

Uses config/config.yaml for all paths and hyperparameters.
Note: this is a large dataset (~2.9M rows) — the pipeline may take a few
minutes to run.
"""

from src.pipeline import run_pipeline
from src.utils.config import load_config


def main():
    config = load_config()
    output = run_pipeline(config)

    print("Final cleaned shape:", output["df"].shape)

    print("\nDecision Tree Results:")
    for name, value in output["dt_metrics"].items():
        print(f"  {name}: {value:.4f}")

    print("\nRandom Forest Results (sampled):")
    for name, value in output["rf_metrics"].items():
        print(f"  {name}: {value:.4f}")

    print(f"\nSaved cleaned data to {config['data']['processed_path']}")
    print(f"Saved best model to {config['output']['model_path']}")


if __name__ == "__main__":
    main()
