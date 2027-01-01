from pathlib import Path

from xgboost import XGBRegressor

from src.modeling.training_utils import (
    main_pipeline,
)

TRAIN_PATH = Path("../../../data/processed/predict_1h_data/encoded/train_data.csv")

TEST_PATH = Path("../../../data/processed/predict_1h_data/encoded/test_data.csv")

TARGET = "pm25_target_1h"

REMOVED_FEATURES = [
    "Unnamed: 0",
    "precipitation",
    "weekend_indicator",
    "temperature",
    "dewpoint",
    "wind_u",
    "wind_v",
    "relative_humidity",
    "pm25_lag_24h",
    "pm25_lag_12h",
    "pm25_lag_6h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
    "rain_indicator",
    "day_of_week_Monday",
    "day_of_week_Tuesday",
    "day_of_week_Wednesday",
    "day_of_week_Thursday",
    "day_of_week_Friday",
    "day_of_week_Saturday",
    "day_of_week_Sunday",
]

if __name__ == "__main__":
    main_pipeline(
        TRAIN_PATH,
        TEST_PATH,
        REMOVED_FEATURES,
        XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoostRegressor",
        "None",
        "None",
        apply_scaling=False,
    )
