# City Temperature Prediction 🌡️

An end-to-end regression project predicting daily average temperature for major cities worldwide, covering data cleaning, outlier treatment, exploratory data analysis, and model comparison.

## 📌 Project Overview

This project builds a complete ML pipeline on a large-scale (~2.9M row) global temperature dataset:

- Data cleaning (duplicates, missing values, sentinel value handling)
- Categorical encoding (Region, Country, State, City)
- IQR-based outlier treatment
- Sanity filtering (invalid years, invalid days, non-positive temperatures)
- Exploratory Data Analysis (distribution, monthly/yearly trends, Month × Year heatmap)
- Training and comparing 2 regression models

## 🗂️ Project Structure

```
city-temperature-prediction/
├── config/
│   └── config.yaml            # Paths, preprocessing rules, model hyperparameters
├── data/
│   ├── raw/
│   │   └── README.md           # Instructions to download city_temperature.csv
│   └── processed/              # Cleaned data saved here after running the pipeline
├── notebooks/
│   └── city_temperature_prediction.ipynb   # Full walkthrough notebook
├── src/
│   ├── data/
│   │   └── load_data.py        # Data loading (handles -99 sentinel values)
│   ├── features/
│   │   └── preprocessing.py    # Cleaning, encoding, outlier treatment
│   ├── models/
│   │   └── train_models.py     # Model training & evaluation
│   ├── visualization/
│   │   └── eda_plots.py        # Visualization / EDA functions
│   ├── utils/
│   │   └── config.py           # Config loader
│   └── pipeline.py             # Chains all steps together
├── models/                     # Saved best model (.pkl)
├── reports/
│   └── figures/                # Saved plots
├── main.py                     # Runs the full pipeline end-to-end
├── requirements.txt
└── README.md
```

## 📊 Dataset

This project uses the [Daily Temperature of Major Cities dataset](https://www.kaggle.com/datasets/sudalairajkumar/daily-temperature-of-major-cities).

- ~2.9 million rows: daily average temperature for 321 cities, 1995-2020
- Columns: `Region`, `Country`, `State`, `City`, `Month`, `Day`, `Year`, `AvgTemperature`

**The dataset is not included in this repo** due to its size. See [`data/raw/README.md`](data/raw/README.md) for download instructions.

## ⚠️ A Note on Missing Values

This dataset uses **`-99`** as a sentinel value for missing `AvgTemperature` readings, rather than a standard blank/NaN. This project converts `-99` to `NaN` at load time (`pd.read_csv(..., na_values=[-99])`) so it's handled correctly by the missing-value imputation step, rather than silently being treated as a real (extremely cold) temperature reading.

## 🤖 Models Compared

| Model             | Notes                                                        |
|--------------------|---------------------------------------------------------------|
| Decision Tree      | `max_depth=50`, `min_samples_split=5`, `min_samples_leaf=5`   |
| Random Forest      | 100 trees, trained on a 50,000-row sample for faster iteration |

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/city-temperature-prediction.git
cd city-temperature-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Follow the instructions in [`data/raw/README.md`](data/raw/README.md) to place `city_temperature.csv` in the `data/raw/` folder.

### 4. Run the pipeline
```bash
python main.py
```
Note: this is a large dataset — the full pipeline may take a few minutes to run.

Or explore the full analysis interactively:
```bash
jupyter notebook notebooks/city_temperature_prediction.ipynb
```

## 📈 Key Takeaways

- Temperature shows clear seasonal patterns (monthly averages) and long-term trends (yearly averages) — both visualized via dedicated EDA plots.
- Handling sentinel missing-value markers (like `-99`) correctly at load time is critical — otherwise they'd be treated as valid (and wildly incorrect) temperature readings.
- Random Forest generally outperforms a single Decision Tree by capturing more non-linear geographic and seasonal interactions.

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
