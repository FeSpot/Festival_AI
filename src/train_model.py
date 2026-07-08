"""혼잡도 예측 모델 학습 코드"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MODEL_DIR, MODEL_PATH, PROCESSED_DIR


TARGET = "congestion_score"

TRAINING_DATA_PATH = PROCESSED_DIR / "historical_training_data.csv"

NUMERIC_FEATURES = [
    "festival_day",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_lunch_time",
    "is_dinner_time",
    "is_night_time",
    "is_opening_time",
    "is_closing_time",
    "is_main_event_time",
    "temperature",
    "rain_mm",
    "is_rain",
    "expected_total_visitors",
    "nearby_place_count",
    "nearby_avg_distance_m",
    "distance_m",
]

CATEGORICAL_FEATURES = [
    "festival_name",
    "target_type",      # festival 또는 nearby
    "place_category",   # 주변 장소 유형
]


def load_training_data() -> pd.DataFrame:
    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {TRAINING_DATA_PATH}. "
            "Run `python src/build_historical_training_data.py` first."
        )

    print(f"training data: {TRAINING_DATA_PATH}")
    return pd.read_csv(TRAINING_DATA_PATH)


def train() -> None:
    df = load_training_data()

    # 누락 컬럼이 있으면 기본값 채우기
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = 0
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "unknown"

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=250,
        random_state=42,
        max_depth=12,
        min_samples_leaf=2,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        MODEL_PATH,
    )

    print("모델 학습 완료")
    print(f"저장 위치: {MODEL_PATH}")
    print(f"MAE: {mae:.2f}")
    print(f"R2: {r2:.3f}")


if __name__ == "__main__":
    train()
