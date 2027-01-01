# PM2.5 Air Quality Prediction in Pakistan
 
Hourly PM2.5 prediction using air quality data from OpenAQ and weather data from ERA5. The dataset has 156,062 rows from 15 sensors in Lahore, Karachi, Peshawar, Quetta and Islamabad/Rawalpindi, covering June 2025 to November 2026.
 
## Features
 
- Data collection from OpenAQ and ERA5
- Exploratory data analysis
- Time, lag, rolling statistics, trend, city and rain features
- Cleaning, encoding and a chronological train/test split
- 1-hour-ahead forecasting with four regression models
- Tests for feature engineering and preprocessing
 
## Results (1 hour ahead)
 
Best run per model by R². MAE and RMSE are in µg/m³.
 
| Model | R² | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.8826 | 6.91 | 12.99 |
| Random Forest | 0.8796 | 6.89 | 13.15 |
| Linear Regression | 0.8708 | 7.62 | 13.63 |
| KNN | 0.8276 | 9.04 | 15.74 |
 
Feature sets were compared on the test set (there is no separate validation set), so these scores may be optimistic.
 
Datasets for 24-hour-ahead prediction are prepared, but no 24-hour training scripts are included yet.
 
## Project Structure
 
```
notebooks/                 Exploratory data analysis
scripts/                   Feature engineering and preprocessing runners
src/
  collect_data/            Download and merge data
  feature_engineering/     Feature creation
  preprocessing/           Cleaning, encoding, splitting
  modeling/                Training scripts and experiment results
tests/                     Pytest tests
```
 
## Setup
 
Requires Python 3.12 or newer. Commands below are for Bash (Git Bash on Windows).
 
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn ipython requests python-dotenv cdsapi pytest
```
 
For data collection:
 
- Add `OPENAQ_API_KEY=your_key` to a `.env` file in the project root.
- Configure your Copernicus Climate Data Store key in `~/.cdsapirc`.
- Provide `src/collect_data/data_information/openaq_selected_candidate_stations.csv` (the selected stations list is not included in the repository).
 
Data files are not included in the repository.
 
## Usage
 
Run all commands starting from the project root.
 
Create the data folders:
 
```bash
mkdir -p data/{raw/weather_data,raw_merged,features}
mkdir -p data/processed/clean_data
mkdir -p data/processed/predict_{1h,24h}_data/encoded
```
 
Collect and merge the data:
 
```bash
cd src/collect_data
python download_pm25_hourly_data.py
python download_era5_weather_data.py
python extract_zip_files.py
python merge_pm25_weather.py
cd ../..
```
 
Build features and preprocess:
 
```bash
cd scripts
PYTHONPATH=.. python feature_engineering.py
PYTHONPATH=.. python preprocessing.py
cd ..
```
 
Train a model (replace `XGBoost` with `RandomForest`, `LinearRegression` or `KNN`):
 
```bash
cd src/modeling/XGBoost
PYTHONPATH=../../.. python training_1h.py
cd ../../..
```
 
Run the EDA:
 
```bash
cd notebooks
python 01_eda.py
cd ..
```
 
Run the tests:
 
```bash
python -m pytest tests -v
```
 
