# Data

This project uses the **Daily Temperature of Major Cities** dataset.

From Kaggle:
https://www.kaggle.com/datasets/sudalairajkumar/daily-temperature-of-major-cities

**Dataset summary:**
- ~2.9 million rows: daily average temperature readings for 321 major world cities, 1995-2020
- Columns: `Region`, `Country`, `State`, `City`, `Month`, `Day`, `Year`, `AvgTemperature`
- `State` is mostly missing (most countries don't have a "state" concept)
- **Important:** `-99` is used as a sentinel value for missing `AvgTemperature` readings — this project converts it to `NaN` at load time via `pd.read_csv(..., na_values=[-99])`
