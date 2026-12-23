# City Temperature Prediction

A regression project where I predicted daily average temperature for cities around the world. The dataset is big for a practice project, about 2.9 million rows, which made data cleaning the real work here.

## What I did

- Cleaned the data: duplicates, missing values, and sentinel values like -99 that were used instead of real readings.
- Filtered out impossible values (invalid years and days, non-positive temperatures).
- Treated outliers with the IQR method.
- Explored the data first: distributions, monthly and yearly trends, and a month-by-year heatmap.
- Trained and compared two regression models.

## Structure

- `notebooks/` - the full walkthrough notebook
- `src/` - data loading, preprocessing, training, and visualization code
- `config/config.yaml` - paths and model settings
- `main.py` - runs the whole pipeline

## How to run

```bash
pip install -r requirements.txt
python main.py
```

The dataset is the [Daily Temperature of Major Cities](https://www.kaggle.com/datasets/sudalairajkumar/daily-temperature-of-major-cities) dataset on Kaggle. Download `city_temperature.csv` and put it where `data/raw/README.md` says.

## What I learned

With real-world data, most of my time went into cleaning, not modeling. The sentinel values (-99) especially would have quietly ruined the results if I had not checked the data first.
