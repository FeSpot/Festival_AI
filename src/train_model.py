"""혼잡도 예측 모델 학습 코드"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .config import MODEL_DIR, MODEL_PATH, PROCESSED_DIR
except ImportError:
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


def split_by_latest_year(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, list[int], int]:
    """Use every year before the latest for training and the latest for evaluation."""
    if "date" not in df.columns:
        raise ValueError("Training data must contain a 'date' column for yearly evaluation.")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        invalid_rows = int(parsed_dates.isna().sum())
        raise ValueError(f"Training data contains {invalid_rows} invalid date value(s).")

    years = parsed_dates.dt.year.astype(int)
    available_years = sorted(years.unique().tolist())
    if len(available_years) < 2:
        raise ValueError("Yearly evaluation requires training data from at least two years.")

    evaluation_year = available_years[-1]
    training_years = available_years[:-1]
    train_mask = years < evaluation_year
    evaluation_mask = years == evaluation_year
    return train_mask, evaluation_mask, training_years, evaluation_year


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

    train_mask, evaluation_mask, training_years, evaluation_year = (
        split_by_latest_year(df)
    )
    X_train = X.loc[train_mask]
    X_test = X.loc[evaluation_mask]
    y_train = y.loc[train_mask]
    y_test = y.loc[evaluation_mask]

    print("evaluation strategy: latest-year holdout")
    training_year_labels = ", ".join(map(str, training_years))
    print(f"training years: {training_year_labels} ({len(X_train):,} rows)")
    print(f"evaluation year: {evaluation_year} ({len(X_test):,} rows)")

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

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    # Refit on every available year after evaluation so the saved model uses
    # the latest observations as well.
    pipeline.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "evaluation": {
                "strategy": "latest_year_holdout",
                "training_years": training_years,
                "evaluation_year": evaluation_year,
                "training_rows": len(X_train),
                "evaluation_rows": len(X_test),
            },
        },
        MODEL_PATH,
    )

    print("모델 학습 완료")
    print(f"저장 위치: {MODEL_PATH}")
    print(f"MAE: {mae:.2f}")
    print(f"R2: {r2:.3f}")


if __name__ == "__main__":
    train()
