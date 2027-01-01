# %% [markdown]
# # Exploratory Data Analysis: PM2.5 and Weather in Pakistan
#
# This notebook explores hourly PM2.5 and weather data from **15 monitoring sensors** in five city groups (Lahore, Karachi, Peshawar, Quetta and Islamabad/Rawalpindi). The dataset has **156,062 rows** covering **June 2025 to November 2026**. The aim is to understand each feature and to decide what feature engineering, preprocessing and scaling are needed before modelling. Two prediction targets are planned: PM2.5 **1 hour ahead** and **24 hours ahead**.
#
# Some features are created in this notebook only to explore them. The steps below are **planned for the next stages** and have not been applied to a final dataset yet. The details and reasons are given in the section of each feature.
#
# ## Summary of Planned Work
#
# ### 1. Feature Engineering (to do)
# - Create `city` from `station_name`.
# - Convert `datetime_utc` to Pakistan local time (`datetime_local`), then create time features from it: month, hour of day, day of week, day of month, season and weekend indicator.
# - Create two targets: `pm25_target_1h` and `pm25_target_24h`.
# - Create PM2.5 lag features (1, 2, 3, 6, 12 and 24 hours).
# - Create PM2.5 rolling statistics (3-, 6-, 12- and 24-hour means, plus 24-hour standard deviation, maximum and minimum).
# - Create the binary `pm25_trend` feature.
# - Create a binary `rain_indicator` from precipitation.
#
# ### 2. Preprocessing (to do)
# - Drop columns that are not needed: the empty original `city`, `location_id`, `station_name`, `unit` and, after splitting, `datetime_utc` and `datetime_local`.
# - Handle missing values in the lag, rolling, trend and target features.
# - Build two separate datasets: one for the 1-hour target and one for the 24-hour target.
# - Split the data in chronological order into training and test sets.
# - Encode categorical features (one-hot) and cyclical features (sine and cosine).
# - Test transformations for skewed features and for the target.
# - Keep the outliers.
#
# ### 3. Scaling (to do)
# - Scale the numerical features after the train/test split, fitting the scaler on training data only.
# - Apply scaling only for models that need it.
# - Compare `StandardScaler` and `RobustScaler`.
#
# ### 4. Experiments (to do)
# - Compare imputation methods for the lag features.
# - Compare transformations for skewed features and for the target.
# - Test whether to use `sensor_id` (one-hot) in each model.
# - Test interaction features (hour of day with season and city) for linear models.
# - Compare all models with a `same as now` baseline.
# - Test `wind direction` (sine and cosine) as an extra feature for linear models.
# - Test walk-forward (time-series) validation, so models are evaluated on several later time periods, including winter, in addition to a single chronological split.

# %% [markdown]
# ### Imports
#
# Libraries used in this notebook:
# - `numpy` and `pandas` for calculations and data handling.
# - `matplotlib` and `seaborn` for charts.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

pd.set_option("display.max_rows", 100)
pd.set_option("display.max_columns", 50)

# %% [markdown]
# ### Load Dataset
#
# The merged dataset (PM2.5 readings combined with weather variables) is loaded from `../data/raw_merged/pakistan_pm25_weather_merged.csv`. The `datetime_utc` column is read directly as a datetime.

# %%
df = pd.read_csv(
    "../data/raw_merged/pakistan_pm25_weather_merged.csv", parse_dates=["datetime_utc"]
)

# %% [markdown]
# ### Initial Dataset Inspection
#
# The shape, duplicate records and missing values were checked, and the first 10 rows were previewed.
#
# - The dataset contains **156,062 rows and 15 columns**.
# - No duplicate records were found.
# - The `city` column is missing in all 156,062 rows (100%).
# - All other columns are complete, with no missing values.
# - The data is hourly, but some hours are missing as whole rows, so they do not show up in the missing-value check. Each sensor should have 11,904 hourly rows (June 24, 2025 to November 1, 2026), which would give 178,560 rows for 15 sensors. The dataset has 156,062 rows, so about 12.6% of the expected hours are absent.
#
# **Observation:** The original `city` column holds no usable information. Missing hours are not filled in the dataset. They will create missing values when lag, trend and target features are built.
#
# **Planned action:** Replace the empty `city` column with a new `city` feature built from `station_name` (see the City section).

# %%
print("Shape of dataframe: ", df.shape)
print("Duplicate Values: ", df.duplicated().sum())
print("Missing Values: ", df.isnull().sum())

# %%
display(df.head(10))

# %% [markdown]
# ### Sensor ID
#
# - `sensor_id` is a nominal categorical feature stored as an integer (`int64`).
# - It contains **15** unique sensor IDs.
# - Each sensor contributes a different number of rows, from **7,980** to **11,835**.
# - Average PM2.5 differs widely between sensors, from about **22.1** to **125.9 µg/m³**.
#
# **Observation:** Sensors behave differently, so `sensor_id` may be a useful feature.
#
# **Planned action:**
# - Apply one-hot encoding to convert sensor IDs into separate binary features. Its use will depend on the requirements of each experimental model.
# - No scaling is needed for one-hot columns.

# %%
print(f"Data type: {df["sensor_id"].dtype}")
print(f"Number of unique values: {df["sensor_id"].nunique()}")
print(f"Values per Sensor:\n{df['sensor_id'].value_counts()}")

# %%
print("Mean PM2.5 by the sensors:")
print(df.groupby("sensor_id")["pm25"].mean())

# %% [markdown]
# ### Location ID
#
# - Each `sensor_id` is linked to exactly one `location_id`.
# - The dataset has 15 unique sensor IDs and 15 unique location IDs, and the number of rows per location matches the number of rows per sensor.
# - Both columns describe the same grouping, so `location_id` adds no new information.
#
# **Planned action:** Drop `location_id` to avoid a duplicate feature.

# %%
print(f"Data type: {df["location_id"].dtype}")
print(f"Number of unique values: {df["location_id"].nunique()}")
print(f"Values per Sensor:\n{df['location_id'].value_counts()}")

# %%
df.groupby("sensor_id")["location_id"].nunique()

# %% [markdown]
# ### Station Name
#
# - `station_name` is a text feature with **15** unique values.
# - Each `sensor_id` is linked to exactly one `station_name`, so each station name matches one sensor (as with `location_id`).
# - The original `city` column is completely empty, so the station name is the only source of city information.
#
# **Planned action:** Use `station_name` to create a new `city` feature. Keep the column until the city information has been created and checked, then drop it to avoid duplicate information.

# %%
print(f"Data type: {df["station_name"].dtype}")
print(f"Number of unique values: {df["station_name"].nunique()}")
print(f"Unique values: {df['station_name'].unique()}")

# %% [markdown]
# ### City
#
# - The original `city` column was 100% missing.
# - City values were created from `station_name` using a manual mapping, so this notebook can explore city-level patterns.
# - `city` is a nominal categorical feature with **5** values, and each city has **3** stations.
# - Islamabad and Rawalpindi were combined into one category, because they are geographically connected and commonly treated as one urban region.
# - Average PM2.5 by city:
#
# | City | Average PM2.5 (µg/m³) |
# |---|---|
# | Lahore | 98.9 |
# | Peshawar | 96.3 |
# | Islamabad/Rawalpindi | 59.0 |
# | Karachi | 43.6 |
# | Quetta | 40.2 |
#
# **Observation:** PM2.5 levels differ clearly between cities, so `city` is likely to be useful for prediction.
#
# **Planned action:**
# - Create `city` again in the feature engineering step using the same mapping, and replace the empty original column.
# - Drop `station_name` after the city values have been created and checked.
# - Apply one-hot encoding to convert city values into separate binary features. Its use will depend on the requirements of each experimental model.
# - No scaling is needed for one-hot columns.

# %%
# Manual mapping of each station to its city.
# Islamabad and Rawalpindi are grouped as one region.
station_to_city = {
    "Learning Alliance Intl. DHA": "Lahore",
    "Rawalpindi Women University": "Islamabad/Rawalpindi",
    "WASA Head Office 1": "Islamabad/Rawalpindi",
    "Model Town": "Lahore",
    "E11/4 Sector Islamabad": "Islamabad/Rawalpindi",
    "Abasyn University": "Peshawar",
    "IMSciences Institute Peshwar": "Peshawar",
    "WWF Office ": "Peshawar",
    "Gulberg III": "Lahore",
    "University of Balochistan": "Quetta",
    "G3 Engineering Consultancy, Quetta": "Quetta",
    "Helping hand Balochestan": "Quetta",
    "Urban Resource Center": "Karachi",
    "Zafar Memon DHA": "Karachi",
    "Asif Gulistan-e-Johar": "Karachi",
}
df["city"] = df["station_name"].map(station_to_city)

# %%
print(f"Data type: {df["city"].dtype}")
print(f"Number of unique values: {df["city"].nunique()}")
print("Stations per city:")
print(df.groupby("city")["station_name"].nunique())
print("Average pm2.5 by city:")
print(df.groupby("city")["pm25"].mean())

# %% [markdown]
# ### Datetime (`datetime_utc`)
#
# - `datetime_utc` is a datetime feature in the UTC time zone (`datetime64[us, UTC]`).
# - The data runs from **June 24, 2025 to November 1, 2026**.
# - No duplicate records were found within any sensor.
#
# **Observation:** The column is the source of all time-based features and is needed to order the data in time.
#
# **Planned action:**
# - Extract time features from it (month, hour of day, day of week, day of month, season and weekend indicator).
# - Use it to split the data into training and test sets in chronological order.
# - Drop it afterwards.

# %%
print(f"Data type: {df['datetime_utc'].dtype}")
print(f"Start Date: {df['datetime_utc'].min()}")
print(f"End Date: {df['datetime_utc'].max()}")
print("Duplicate values per sensor:")
print(df.groupby("sensor_id").apply(lambda x: x.duplicated().sum()))

# %%
# Convert UTC timestamps to Pakistan local time (UTC+5), so that hour, day and
# weekend features follow the local calendar
df["datetime_local"] = df["datetime_utc"].dt.tz_convert("Asia/Karachi")

# %% [markdown]
# ### Month
#
# - `month` was extracted from `datetime_local` for exploration.
# - It is a cyclical feature stored as an integer (`int32`) and contains all 12 calendar months.
# - Average PM2.5 is highest in December (**173.7**), November (**147.0**) and January (**133.8**), and lowest from April to August (about **35.7–37.0**).
#
# **Observation:** PM2.5 shows strong seasonal variation.
#
# **Planned action:**
# - Create `month_sin` and `month_cos` using sine and cosine cyclical encoding.
# - No scaling is needed for these two features, because their values are already between -1 and 1.

# %%
df["month"] = df["datetime_local"].dt.month
print(f"Data type: {df['month'].dtype}")
print(f"Number of missing values: {df['month'].isna().sum()}")
print(f"Number of unique values: {df['month'].nunique()}")
print("Average PM2.5 by months:")
print(df.groupby("month")["pm25"].mean())

# %% [markdown]
# ### Hour of Day
#
# - `hour_of_day` was extracted from `datetime_local` for exploration.
# - It is a cyclical feature stored as an integer (`int32`) and contains all 24 hours.
# - Average PM2.5 is highest around 22:00 (**82.4**) and again around 08:00 UTC (**81.0**), and lowest at 15:00 UTC (**46.2**).
#
# **Observation:** PM2.5 follows a clear daily pattern.
#
# **Planned action:**
# - Create `hour_sin` and `hour_cos` using sine and cosine cyclical encoding.
# - No scaling is needed for these two features, because their values are already between -1 and 1.

# %%
df["hour_of_day"] = df["datetime_local"].dt.hour
print(f"Data type: {df['hour_of_day'].dtype}")
print(f"Number of missing values: {df['hour_of_day'].isna().sum()}")
print(f"Number of unique values: {df['hour_of_day'].nunique()}")
print("Average PM2.5 by hours:")
print(df.groupby("hour_of_day")["pm25"].mean())

# %% [markdown]
# ### Day of Week
#
# - `day_of_week` was extracted from `datetime_local` for exploration.
# - It is stored as text (`str`) and contains all seven weekdays, with no missing values.
# - Overall average PM2.5 changes little across weekdays, from about **67.96** (Thursday) to **70.66** (Monday).
# - Station-level averages were also checked. Some sensors are stable (for example sensor 13351512: 21.4–22.5), while others vary more (for example sensor 13340547: 39.6–61.6).
#
# **Observation:** The overall weekday effect is small, but the station-level differences suggest the feature may still carry useful information.
#
# **Planned action:**
# - Apply one-hot encoding, because weekdays are nominal categories and should not be given numbers from 1 to 7.
# - No missing-value treatment, scaling or outlier treatment is needed.

# %%
df["day_of_week"] = df["datetime_local"].dt.day_name()
print(f"Data type: {df['day_of_week'].dtype}")
print(f"Number of missing values: {df['day_of_week'].isna().sum()}")
print(f"Number of unique values: {df['day_of_week'].nunique()}")
print("Average PM2.5 by day of week:")
print(df.groupby("day_of_week")["pm25"].mean())

# %%
print("Average PM2.5 by day of week for different stations:")
display(df.groupby(["sensor_id", "day_of_week"])["pm25"].mean())

# %% [markdown]
# ### Day of Month
#
# - `day_of_month` was extracted from `datetime_local` for exploration.
# - It is stored as an integer (`int32`) and contains 31 values (1–31), with no missing values.
# - Average PM2.5 changes from day to day, from about **60.5** (day 6) to **77.0** (day 18), with no steady increase or decrease.
#
# **Observation:** The pattern looks irregular. Calendar day is not an evenly spaced repeating cycle like hour or month.
#
# **Planned action:**
# - Keep `day_of_month` as an integer feature first.
# - Also test `day_of_month_sin` and `day_of_month_cos`, using the actual number of days in each calendar month instead of a fixed 31-day cycle. This handles month boundaries more accurately.
# - No missing-value treatment or outlier treatment is needed.
# - Scaling is not needed for the sine and cosine versions or for tree-based models. If the integer version is used in a scale-sensitive model, scale it with the other numerical features.

# %%
df["day_of_month"] = df["datetime_local"].dt.day
print(f"Data type: {df['day_of_month'].dtype}")
print(f"Number of missing values: {df['day_of_month'].isna().sum()}")
print(f"Number of unique values: {df['day_of_month'].nunique()}")
print("Average PM2.5 by day of month:")
print(df.groupby("day_of_month")["pm25"].mean())

# %% [markdown]
# ### Season
#
# - `season` was created from `month` for exploration.
# - It is stored as text (`str`) and has 4 values, with no missing values.
# - Months are grouped into seasons as follows:
#   - **Winter:** December, January, February
#   - **Spring:** March, April
#   - **Summer:** May, June, July, August
#   - **Autumn:** September, October, November
# - Average PM2.5 by season: Winter **135.9**, Autumn **78.9**, Spring **43.6**, Summer **36.1**.
#
# **Observation:** PM2.5 differs strongly between seasons. Winter is the highest and summer the lowest.
#
# **Planned action:**
# - Apply one-hot encoding, because season is a nominal categorical feature.
# - No scaling is needed for one-hot columns.

# %%
season_mapping = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Summer",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}
df["season"] = df["month"].map(season_mapping)
print(f"Data type: {df['season'].dtype}")
print(f"Number of missing values: {df['season'].isna().sum()}")
print(f"Number of unique values: {df['season'].nunique()}")
print("Average PM2.5 by day of season:")
print(df.groupby("season")["pm25"].mean())

# %% [markdown]
# ### Weekend Indicator
#
# - `weekend_indicator` was created from `day_of_week` for exploration.
# - It is a binary integer feature (`int64`) with no missing values: `0` = weekday (Monday–Friday), `1` = weekend (Saturday and Sunday).
# - Overall averages are almost the same: **68.7** on weekdays and **69.2** on weekends.
# - Station-level averages show larger differences for some sensors. For example, sensor 13340547 averages **60.3** on weekdays and **42.5** on weekends, while sensor 13219419 averages **124.3** and **129.9**.
#
# **Observation:** The overall average hides differences at some stations, so the weekend pattern may depend on location.
#
# **Planned action:** Keep the feature as binary (`0` and `1`). No scaling is needed.

# %%
# Saturday and Sunday are treated as the weekend (1); all other days are 0
weekend_mapping = {
    "Monday": 0,
    "Tuesday": 0,
    "Wednesday": 0,
    "Thursday": 0,
    "Friday": 0,
    "Saturday": 1,
    "Sunday": 1,
}
df["weekend_indicator"] = df["day_of_week"].map(weekend_mapping)
print(f"Data type: {df['weekend_indicator'].dtype}")
print(f"Number of missing values: {df['weekend_indicator'].isna().sum()}")
print(f"Number of unique values: {df['weekend_indicator'].nunique()}")
print("Average PM2.5 by day of weekend_indicator:")
print(df.groupby("weekend_indicator")["pm25"].mean())

# %%
print("Average PM2.5 by day of weekend_indicator for different stations:")
print(df.groupby(["sensor_id", "weekend_indicator"])["pm25"].mean())

# %% [markdown]
# ### PM2.5
#
# - `pm25` is a numerical feature stored as `float64`, measured in µg/m³.
# - The mean is **68.84** and the median is **43.30**.
# - Values range from **0.0 to 778.0**, and the standard deviation is **75.69**.
# - The histogram has a long right tail. The boxplot flags many high values above about 146 µg/m³ as outliers.
#
# **Observation:** The feature is highly right-skewed and contains many extreme values. These are considered genuine observations (for example, heavy winter pollution) and will be kept.
#
# **Planned action:**
# - Do not remove the extreme values.
# - Test transformation techniques to reduce skewness and improve performance for models sensitive to skewed targets.

# %%
print(f"Data type: {df['pm25'].dtype}")
print(df["pm25"].describe())
print(f"Skewness of pm25 values: {df['pm25'].skew()}")

# %%
sns.histplot(df["pm25"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["pm25"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Target 1: `pm25_target_1h`
#
# - Created using timestamp matching within each `sensor_id`.
# - It holds the PM2.5 value recorded exactly one hour after the current timestamp.
# - The original `pm25` column is unchanged and still holds the current measurement.
# - Missing target values: **2,365**. Sample rows with missing values were inspected.
#
# **Observation:** Values are missing where no measurement exists exactly one hour ahead. No separate distribution or outlier analysis was done, because the target comes from `pm25`.
#
# **Planned action:**
# - Create the target again in the feature engineering step.
# - Drop rows with a missing `pm25_target_1h` before training the one-hour models.
# - Do not fill missing target values, because this would create artificial target measurements.

# %%
# 1-hour-ahead target: match each row with the PM2.5 value recorded 1 hour later for the same sensor.
# Timestamp matching is used instead of row shifting, so missing hours do not shift the values.
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

future = df[["sensor_id", "datetime_local", "pm25"]].copy()

future_1h = future.copy()
# Move timestamps back by 1 hour, so a row at time t is matched with the PM2.5 value at t + 1 hour
future_1h["datetime_local"] -= pd.Timedelta(hours=1)

# Left join keeps every row (NaN where no value exists 1 hour later).
# validate='one_to_one' stops the merge if any sensor/timestamp pair is duplicated.
df = df.merge(
    future_1h.rename(columns={"pm25": "pm25_target_1h"}),
    on=["sensor_id", "datetime_local"],
    how="left",
    validate="one_to_one",
)

# %%
print(f"Number of missing values: {df['pm25_target_1h'].isna().sum()}")

# %%
# Preview rows with missing values (at this point only the new target column has gaps)
display(df[df.isna().any(axis=1)].head())

# %% [markdown]
# ### Target 2: `pm25_target_24h`
#
# - Created using timestamp matching within each `sensor_id`.
# - It holds the PM2.5 value recorded exactly 24 hours after the current timestamp.
# - Missing target values: **7,338**.
#
# **Observation:** Values are missing where no measurement exists exactly 24 hours ahead. No separate distribution or outlier analysis was done, because the target comes from `pm25`.
#
# **Planned action:**
# - Create the target again in the feature engineering step.
# - Drop rows with a missing `pm25_target_24h` before training the 24-hour models. Do not fill missing target values.
# - Keep two separate modelling datasets:
#   - One-hour dataset: remove rows missing `pm25_target_1h`.
#   - Twenty-four-hour dataset: remove rows missing `pm25_target_24h`.
#
# This keeps more rows for the one-hour task, instead of removing rows that are missing either target.

# %%
# 24-hour-ahead target: same method as the 1-hour target, with a 24-hour shift
future_24h = future.copy()
future_24h["datetime_local"] -= pd.Timedelta(hours=24)

df = df.merge(
    future_24h.rename(columns={"pm25": "pm25_target_24h"}),
    on=["sensor_id", "datetime_local"],
    how="left",
    validate="one_to_one",
)

# %%
print(f"Number of missing values: {df['pm25_target_24h'].isna().sum()}")

# %% [markdown]
# ### PM2.5 Lag Features
#
# **What was done in this notebook (exploration):**
# - Six lag features were created from `pm25`: `pm25_lag_1h`, `pm25_lag_2h`, `pm25_lag_3h`, `pm25_lag_6h`, `pm25_lag_12h` and `pm25_lag_24h`.
# - Each feature holds the PM2.5 value recorded at an exact earlier timestamp for the same sensor.
# - Timestamp matching was used instead of row shifting, so missing hours are handled correctly. Records were sorted by `sensor_id` and `datetime_utc` first.
# - The six lag features had **27,980** missing values in total, because no measurement exists at the exact earlier timestamp.
#
# **Missing-value handling that was tested:**
# 1. **Forward fill:** applied separately within each sensor and limited to one missing row (`ffill(limit=1)`). It uses only the most recent earlier value. Missing lag values dropped from 27,980 to **15,282**, and **10,512** rows still had at least one missing lag.
# 2. **Historical conditional mean:** a 30-day rolling mean of each lag feature, using only earlier timestamps.
#    - First level: the same `sensor_id`, `day_of_week` and `hour_of_day`.
#    - Second level (for values still missing): the same `sensor_id` only.
#    - No future measurements are used, and imputed values are not reused in later calculations.
# 3. After both steps, **385** rows still had at least one missing lag value.
#
# **Planned action:**
# - Create the six lag features again in the feature engineering step, using the same timestamp-based method.
# - Apply the same two imputation steps, then drop the remaining 385 rows.
# - Do not use the overall dataset mean or backward fill.
# - Scale the lag features together with `pm25` for scale-sensitive models. If the target is transformed, apply the same transformation to the lag features.
#
# **Planned experiment:** Compare the 30-day rolling mean with an expanding historical mean (all available past observations). Evaluate both separately for the 1-hour and 24-hour tasks. Also test dropping all rows with missing lag values.

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

history = df[["sensor_id", "datetime_local", "pm25"]].copy()

# Each lag is built by moving timestamps forward, so a row at time t is matched with
# the PM2.5 value recorded `hours` earlier for the same sensor
for hours in [1, 2, 3, 6, 12, 24]:
    lag = history.copy()
    lag["datetime_local"] += pd.Timedelta(hours=hours)

    df = df.merge(
        lag.rename(columns={"pm25": f"pm25_lag_{hours}h"}),
        on=["sensor_id", "datetime_local"],
        how="left",
        validate="one_to_one",
    )

# Restore chronological order
df = df.sort_values(["sensor_id", "datetime_utc"]).reset_index(drop=True)

# %%
lag_columns = [f"pm25_lag_{h}h" for h in [1, 2, 3, 6, 12, 24]]

print(df[lag_columns].isnull().sum().sum())
pd.set_option("display.max_columns", None)
display(df[df[lag_columns].isna().any(axis=1)].head())

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

lag_columns = [
    "pm25_lag_1h",
    "pm25_lag_2h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_12h",
    "pm25_lag_24h",
]

# Lag imputation, step 1: use the previous row's value to fill short gaps
# Forward fill at most one consecutive missing value per sensor
df[lag_columns] = df.groupby("sensor_id")[lag_columns].ffill(limit=1)

# Check remaining missing values
print(f"Remaining missing values: {df[lag_columns].isnull().sum().sum()}")

# %%
rows_with_missing = df[lag_columns].isnull().any(axis=1).sum()

print("Rows with at least one missing lag value:", rows_with_missing)
print("Rows without missing lag values:", len(df) - rows_with_missing)

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

lag_columns = [
    "pm25_lag_1h",
    "pm25_lag_2h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_12h",
    "pm25_lag_24h",
]


# Lag imputation, step 2: mean of the previous 30 days of values.
# closed='left' excludes the current row, so only earlier timestamps are used.
# min_periods=1 returns a mean as soon as one earlier value exists.
def historical_rolling_mean(values, timestamps):
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(timestamps))
    return series.rolling("30D", closed="left", min_periods=1).mean().to_numpy()

# %%
# Fill each lag feature in two levels: first the same sensor, weekday and hour,
# then the same sensor only (for values that are still missing)
for col in lag_columns:

    # Preserve original observed values as the imputation source
    original = df[col].copy()

    # First: sensor + day of week + hour
    groups = df.groupby(["sensor_id", "day_of_week", "hour_of_day"], sort=False).indices

    for positions in groups.values():
        means = historical_rolling_mean(
            original.iloc[positions], df["datetime_utc"].iloc[positions]
        )

        missing = original.iloc[positions].isna().to_numpy()
        # Fill only rows that are missing and have at least one earlier value to average
        fillable = missing & ~np.isnan(means)

        df.loc[positions[fillable], col] = means[fillable]

    # Second: sensor-level historical mean for remaining missing values
    sensor_groups = df.groupby("sensor_id", sort=False).indices

    for positions in sensor_groups.values():
        means = historical_rolling_mean(
            original.iloc[positions], df["datetime_local"].iloc[positions]
        )

        missing = df[col].iloc[positions].isna().to_numpy()
        fillable = missing & ~np.isnan(means)

        df.loc[positions[fillable], col] = means[fillable]

# %%
# Check remaining missing values
print(df[lag_columns].isnull().sum())

print("Rows with at least one missing lag:", df[lag_columns].isnull().any(axis=1).sum())

# %% [markdown]
# ### PM2.5 Rolling Statistics Features
#
# **What was done in this notebook (exploration):**
# - Seven rolling statistics were created from past `pm25` measurements:
#   - `pm25_roll_mean_3h`, `pm25_roll_mean_6h`, `pm25_roll_mean_12h`, `pm25_roll_mean_24h`
#   - `pm25_roll_std_24h`, `pm25_roll_max_24h`, `pm25_roll_min_24h`
# - Each feature is calculated separately for each `sensor_id`, using time-based windows instead of row counts so missing hours are handled correctly.
# - `closed='left'` leaves out the current timestamp, so only earlier measurements are used.
# - Each rolling feature needs readings for at least about half of its window: 2 of 3 hours for the 3-hour mean, 3 of 6 for the 6-hour mean, 6 of 12 for the 12-hour mean, and 12 of 24 for the 24-hour mean, standard deviation, maximum and minimum.
# - The original `pm25` values were used, not the imputed lag features.
# - **3,908** rows had at least one missing rolling value, mainly rows with too little history in the required window.
# - Forward fill within each sensor, limited to one missing row (`ffill(limit=1)`), left **3,244** rows with missing values.
#
# **Planned action:**
# - Create the seven features again in the feature engineering step.
# - Apply the same forward fill, then drop the remaining 3,244 rows.
# - Keep all seven features for the model experiments.
# - Use past data only, to prevent future-data leakage.
# - Scale the rolling features together with `pm25` for scale-sensitive models. If the target is transformed, apply the same transformation to them.

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

# (window, new feature name, statistic, minimum observations required)
rolling_features = [
    ("3h", "pm25_roll_mean_3h", "mean", 1),
    ("6h", "pm25_roll_mean_6h", "mean", 3),
    ("12h", "pm25_roll_mean_12h", "mean", 6),
    ("24h", "pm25_roll_mean_24h", "mean", 12),
    ("24h", "pm25_roll_std_24h", "std", 12),
    ("24h", "pm25_roll_max_24h", "max", 12),
    ("24h", "pm25_roll_min_24h", "min", 12),
]

# closed='left' leaves out the current timestamp, so each feature uses past PM2.5 values only.
# Time-based windows are used instead of row counts, so missing hours are handled correctly.
for window, feature, statistic, min_periods in rolling_features:

    df[feature] = np.nan

    for sensor_id, group in df.groupby("sensor_id", sort=False):

        historical_pm25 = pd.Series(
            group["pm25"].to_numpy(), index=pd.DatetimeIndex(group["datetime_local"])
        )

        rolling_values = historical_pm25.rolling(
            window=window, closed="left", min_periods=min_periods
        ).agg(statistic)

        df.loc[group.index, feature] = rolling_values.to_numpy()

# Restore chronological ordering
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

# %%
# Check missing values
rolling_columns = [item[1] for item in rolling_features]

print(df[rolling_columns].isnull().sum())

print(
    "Rows with at least one missing rolling feature:",
    df[rolling_columns].isnull().any(axis=1).sum(),
)

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

rolling_columns = [
    "pm25_roll_mean_3h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_12h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_24h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
]

# Lag imputation, step 1: use the previous row's value to fill short gaps
# Forward fill at most one consecutive missing value per sensor
df[rolling_columns] = df.groupby("sensor_id")[rolling_columns].ffill(limit=1)

print(
    "Rows with at least one missing rolling feature:",
    df[rolling_columns].isnull().any(axis=1).sum(),
)

# %% [markdown]
# ### PM2.5 Trend Feature (`pm25_trend`)
#
# **What was done in this notebook (exploration):**
# - The current PM2.5 value was compared with the value from exactly **3 hours earlier**, matched by `sensor_id` and `datetime_local`.
# - The feature is binary:
#   - `1`: current PM2.5 is higher than 3 hours earlier (increasing).
#   - `0`: current PM2.5 is lower than or equal to 3 hours earlier (decreasing or unchanged).
# - Exact timestamp matching was used instead of row shifting, so missing hours are handled correctly.
# - **3,767** values were missing at first, because the exact 3-hour-earlier measurement was not available.
# - Forward fill within each sensor, limited to one missing row, left **1,620** missing values.
#
# **Planned action:**
# - Create the feature again in the feature engineering step.
# - Apply the same forward fill, then drop the remaining 1,620 rows.
# - Keep `pm25_trend` as a binary feature (`0`/`1`). No scaling or one-hot encoding is needed.

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

# Create exact 3-hour historical lookup
previous = df[["sensor_id", "datetime_local", "pm25"]].copy()

previous["datetime_local"] += pd.Timedelta(hours=3)

previous = previous.rename(columns={"pm25": "pm25_previous_3h"})

df = df.merge(
    previous, on=["sensor_id", "datetime_local"], how="left", validate="one_to_one"
)

# Calculate binary trend
# 1 = PM2.5 is higher than 3 hours earlier, 0 = lower or equal.
# Stays NaN when the 3-hour-earlier value is missing.
df["pm25_trend"] = np.where(
    df["pm25_previous_3h"].isna(),
    np.nan,
    (df["pm25"] > df["pm25_previous_3h"]).astype(float),
)

# Remove temporary column
df = df.drop(columns=["pm25_previous_3h"])

print(f"Missing values: {df['pm25_trend'].isnull().sum()}")

# %%
df = df.sort_values(["sensor_id", "datetime_local"]).reset_index(drop=True)

# Forward fill at most one consecutive missing value per sensor
df["pm25_trend"] = df.groupby("sensor_id")["pm25_trend"].ffill(limit=1)

# Check remaining missing values
print(df["pm25_trend"].isnull().sum())

# %% [markdown]
# ### Unit
#
# - `unit` gives the measurement unit of PM2.5 (µg/m³).
# - It has the same value in every row (only 1 unique value).
# - A column with no variation gives a model no useful information.
#
# **Planned action:** Drop `unit`.

# %%
print(f"Units used: {df['unit'].nunique()}")

# %% [markdown]
# ### Temperature
#
# - `temperature` is a numerical feature stored as `float64`.
# - Values range from **-9.20°C to 44.06°C**.
# - The mean is **23.78°C** and the standard deviation is **8.20**.
# - Skewness is **-0.67**, which is moderate negative skewness.
# - The histogram has its main peak near 28–30°C and a long tail towards low temperatures. The boxplot flags only low values (below about 2°C) as outliers.
#
# **Observation:** The feature appears suitable as it is.
#
# **Planned action:**
# - Keep the low values, which are likely genuine cold-season readings.
# - Different transformations may be tested later to see whether they improve predictions.
# - Scale the feature for scale-sensitive models.

# %%
print(f"Data type: {df['temperature'].dtype}")
print(df["temperature"].describe())
print(f"Skewness: {df['temperature'].skew()}")

# %%
sns.histplot(df["temperature"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["temperature"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Dewpoint
#
# - `dewpoint` is a numerical feature stored as `float64`.
# - Values range from **-20.93°C to 29.05°C**.
# - The mean is **14.48°C** and the standard deviation is **9.71**.
# - Skewness is **-0.60**, which is moderate negative skewness.
# - Correlation with temperature is **0.67** (moderate and positive).
# - The histogram has a sharp peak around 25°C and a tail towards low values. The boxplot flags only a few low values (below about -16°C) as outliers.
#
# **Observation:** The feature has very few potential outliers, which are considered genuine and will be kept. The distribution is moderately skewed, and the feature appears suitable as it is.
#
# **Planned action:**
# - Keep the outliers.
# - Test transformation techniques during preprocessing.
# - Scale the feature for scale-sensitive models.

# %%
print(f"Data type: {df['dewpoint'].dtype}")
print(df["dewpoint"].describe())
print(f"Skewness: {df['dewpoint'].skew()}")
print(f"Correlation with temperature: {df['dewpoint'].corr(df['temperature'])}")

# %%
sns.histplot(df["dewpoint"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["dewpoint"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### U-Component of Wind (`wind_u`)
#
# - `wind_u` is a numerical feature stored as `float64`.
# - Values range from **-10.18 to 11.07 m/s**.
# - The mean is **0.60 m/s** and the standard deviation is **2.49**.
# - Skewness is **0.74**, which is moderate positive skewness.
# - The histogram has its main peak near zero with a smaller second bump and a tail towards positive values. The boxplot flags outliers on both sides (above about 6 and below about -5 m/s).
#
# **Observation:** The distribution is reasonably good. The outliers may hold useful information about wind conditions, so they will be kept for now.
#
# **Planned action:**
# - Keep the outliers.
# - Scale the feature for scale-sensitive models.

# %%
print(f"Data type: {df['wind_u'].dtype}")
print(df["wind_u"].describe())
print(f"Skewness: {df['wind_u'].skew()}")

# %%
sns.histplot(df["wind_u"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["wind_u"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### V-Component of Wind (`wind_v`)
#
# - `wind_v` is a numerical feature stored as `float64`.
# - Values range from **-7.89 to 8.30 m/s**.
# - The mean is **0.04 m/s** and the standard deviation is **1.49**.
# - Skewness is **0.14**, which is an almost symmetric distribution.
# - The histogram is bell-shaped. Potential outliers are present on both sides, because the minimum and maximum lie well outside the middle 50% of values (-0.86 to 0.84).
#
# **Observation:** The feature has a good distribution with very little skewness. The potential outliers may represent real wind conditions, so they will be kept.
#
# **Planned action:**
# - Keep the outliers.
# - Scale the feature for scale-sensitive models.

# %%
print(f"Data type: {df['wind_v'].dtype}")
print(df["wind_v"].describe())
print(f"Skewness: {df['wind_v'].skew()}")

# %%
sns.histplot(df["wind_v"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["wind_v"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Precipitation
#
# - `precipitation` is a numerical feature stored as `float64`.
# - Values range from **0.0 to 13.82 mm**.
# - The mean is **0.074** and the median is **0.0**.
# - Skewness is **11.25**, which is extremely high positive skewness.
# - Almost all values are zero or very close to zero, and a small number of much higher values form a long tail. The histogram and boxplot both show this.
#
# **Observation:** The distribution is extremely right-skewed. High values may be genuine rain events, so they will not be removed automatically.
#
# **Planned action:**
# - Keep the high values.
# - Test logarithmic or other suitable transformations to reduce skewness and check their effect on model performance.
# - Scale the feature after any transformation, for scale-sensitive models.

# %%
print(f"Data type: {df['precipitation'].dtype}")
print(df["precipitation"].describe())
print(f"Skewness: {df['precipitation'].skew()}")

# %%
sns.histplot(df["precipitation"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["precipitation"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Rain Indicator
#
# - `rain_indicator` was created from `precipitation` for exploration.
# - It is a binary integer feature: `1` = precipitation above **0.1 mm** (rainy hour), `0` = no or negligible rain.
# - About **8.5%** of the hours are rainy. A threshold of 0.1 mm was chosen because many precipitation values are tiny (above 0 mm would mark 26.6% of hours as rainy).
#
# **Observation:** PM2.5 is about 32 µg/m³ (roughly 45%) lower in rainy hours, for both the 1-hour and 24-hour targets. The flag separates the two groups clearly, so it looks like a useful feature.
#
# **Planned action:**
# - Create `rain_indicator` again in the feature engineering step, using the same 0.1 mm threshold.
# - Keep the original `precipitation` as well, and test the flag and the transformed values separately and together.
# - Keep it as a binary feature (`0`/`1`). No scaling is needed.

# %%
# Count rows above different rain thresholds to choose a cut-off
for t in [0, 0.01, 0.1, 1]:
    share = df["precipitation"] > t
    print(f"precipitation > {t}: {share.sum()} rows ({share.mean():.1%})")

# %%
# Rain flag: 1 = rain above the chosen threshold, 0 = no (or negligible) rain
df["rain_indicator"] = (df["precipitation"] > 0.1).astype(int)

# %%
df.groupby("rain_indicator")["pm25_target_1h"].mean()

# %%
df.groupby("rain_indicator")["pm25_target_24h"].mean()

# %% [markdown]
# ### Boundary Layer Height
#
# - `boundary_layer_height` is a numerical feature stored as `float64`.
# - Values range from **10.30 to 4,682.44 m**.
# - The mean is **520.74 m** and the standard deviation is **653.44**.
# - Skewness is **1.95**, which is strong positive skewness.
# - The histogram shows many very low values and a long right tail. The boxplot flags values above about 1,800 m as outliers.
#
# **Observation:** The feature is highly right-skewed and has many potential outliers across a wide range.
#
# **Planned action:**
# - Retain the outliers.
# - Test logarithmic or other suitable transformations during preprocessing to reduce skewness.
# - Scale the feature after any transformation, for scale-sensitive models.

# %%
print(f"Data type: {df['boundary_layer_height'].dtype}")
print(df["boundary_layer_height"].describe())
print(f"Skewness: {df['boundary_layer_height'].skew()}")

# %%
sns.histplot(df["boundary_layer_height"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["boundary_layer_height"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Relative Humidity
#
# - `relative_humidity` is a numerical feature stored as `float64`.
# - Values range from **3.25% to 100%**.
# - The mean is **61.12%** and the standard deviation is **22.57**.
# - Skewness is **-0.45**, which is slight negative skewness.
#
# **Observation:** Based on the skewness value, the distribution is fairly balanced with no sign of severe skewness. The feature appears suitable as it is.
#
# **Planned action:**
# - Scale the feature for scale-sensitive models.

# %%
print(f"Data type: {df['relative_humidity'].dtype}")
print(df["relative_humidity"].describe())
print(f"Skewness: {df['relative_humidity'].skew()}")

# %%
sns.histplot(df["relative_humidity"])
plt.grid(False)
plt.show()

# %%
# NOTE: this plots boundary_layer_height, not relative_humidity (see the verdict in the Relative Humidity section)
sns.boxplot(df["relative_humidity"])
plt.grid(False)
plt.show()

# %% [markdown]
# ### Wind Speed
#
# - `wind_speed` is a numerical feature stored as `float64`.
# - Values range from **0.001 to 11.15 m/s**.
# - The mean is **2.37 m/s** and the standard deviation is **1.78**.
# - Skewness is **1.64**, which is strong positive skewness.
# - The histogram peaks at low speeds and has a long right tail. The boxplot flags values above about 5.2 m/s as outliers.
#
# **Observation:** The feature is considerably right-skewed, with some potentially extreme values.
#
# **Planned action:**
# - Test logarithmic or other suitable transformations during preprocessing to reduce skewness and check their effect on model performance.
# - Scale the feature after any transformation, for scale-sensitive models.

# %%
print(f"Data type: {df['wind_speed'].dtype}")
print(df["wind_speed"].describe())
print(f"Skewness: {df['wind_speed'].skew()}")

# %%
sns.histplot(df["wind_speed"])
plt.grid(False)
plt.show()

# %%
sns.boxplot(df["wind_speed"])
plt.grid(False)
plt.show()
