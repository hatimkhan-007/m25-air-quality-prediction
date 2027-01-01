from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PowerTransformer, StandardScaler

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
    "pm25_lag_24h",
    "pm25_lag_12h",
    "pm25_roll_max_24h",
    "pm25_roll_min_24h",
]

if __name__ == "__main__":
    main_pipeline(
        TRAIN_PATH,
        TEST_PATH,
        REMOVED_FEATURES,
        RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForestRegressor",
        PowerTransformer(method="yeo-johnson", standardize=False),
        StandardScaler(),
        apply_scaling=True,
    )
