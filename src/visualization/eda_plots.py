"""
Exploratory Data Analysis / visualization utilities for the City
Temperature Prediction project.
"""

import matplotlib.pyplot as plt
import pandas as pd

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def plot_temperature_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot a histogram of AvgTemperature with a vertical line marking the mean.

    Args:
        df (pd.DataFrame): Input dataframe with an 'AvgTemperature' column.
        save_path (str, optional): If provided, save the figure to this path.
    """
    plt.figure()
    plt.hist(df["AvgTemperature"], bins=50, color="skyblue", edgecolor="black")
    plt.axvline(
        df["AvgTemperature"].mean(),
        color="red", linestyle="--", linewidth=2,
        label=f'Mean: {df["AvgTemperature"].mean():.1f}',
    )
    plt.title("Distribution of AvgTemperature After Preprocessing")
    plt.xlabel("AvgTemperature")
    plt.ylabel("Number of Days")
    plt.grid(True, alpha=0.3)
    plt.legend()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_monthly_average(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot a bar chart of average temperature by month, with value labels.

    Args:
        df (pd.DataFrame): Input dataframe with 'Month' and 'AvgTemperature' columns.
        save_path (str, optional): If provided, save the figure to this path.
    """
    plt.figure(figsize=(10, 6))

    monthly_avg = df.groupby("Month")["AvgTemperature"].mean()

    plt.bar(monthly_avg.index, monthly_avg.values, color="skyblue", edgecolor="black")
    plt.title("Average Temperature by Month")
    plt.xlabel("Month")
    plt.ylabel("Avg Temperature (°F)")
    plt.grid(True, alpha=0.3, axis="y")
    plt.xticks(range(1, 13), MONTH_LABELS)

    for i, value in enumerate(monthly_avg.values, 1):
        plt.text(i, value + 0.5, f"{value:.1f}", ha="center", va="bottom")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_month_year_heatmap(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot a heatmap of average temperature across Month x Year.

    Args:
        df (pd.DataFrame): Input dataframe with 'Month', 'Year', 'AvgTemperature' columns.
        save_path (str, optional): If provided, save the figure to this path.
    """
    plt.figure(figsize=(10, 6))

    heatmap_data = df.pivot_table(values="AvgTemperature", index="Month", columns="Year", aggfunc="mean")

    plt.imshow(heatmap_data.values, cmap="hot", aspect="auto")
    plt.colorbar(label="Temperature (°F)")
    plt.title("Temperature Heatmap (Month × Year)")
    plt.xlabel("Year")
    plt.ylabel("Month")

    plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns, rotation=90)
    plt.yticks(range(len(heatmap_data.index)), MONTH_LABELS)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_yearly_trend(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plot the average temperature trend across years (a simple line plot).

    Args:
        df (pd.DataFrame): Input dataframe with 'Year' and 'AvgTemperature' columns.
        save_path (str, optional): If provided, save the figure to this path.
    """
    yearly_avg = df.groupby("Year")["AvgTemperature"].mean()

    plt.figure()
    plt.plot(yearly_avg.index, yearly_avg.values)
    plt.xlabel("Year")
    plt.ylabel("Average Temperature")
    plt.title("Average Temperature Over Years")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
