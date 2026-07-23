"""혼잡도 예측 코드"""

from __future__ import annotations

from functools import lru_cache
import json

import joblib
import pandas as pd

try:
    from .config import MODEL_PATH, RAW_DIR
    from .features import (
        build_festival_prediction_rows,
        build_nearby_place_prediction_rows,
        congestion_level,
        normalize_festival_period,
    )
except ImportError:
    from config import MODEL_PATH, RAW_DIR
    from features import (
        build_festival_prediction_rows,
        build_nearby_place_prediction_rows,
        congestion_level,
        normalize_festival_period,
    )


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "학습된 모델이 없습니다. 먼저 `python -m src.train_model`을 실행하세요."
        )
    return joblib.load(MODEL_PATH)


def predict_dataframe(
    df: pd.DataFrame,
    model_bundle: dict | None = None,
) -> pd.DataFrame:
    model_bundle = model_bundle or load_model()
    pipeline = model_bundle["pipeline"]
    numeric_features = model_bundle["numeric_features"]
    categorical_features = model_bundle["categorical_features"]

    prediction_input = df.copy()
    for col in numeric_features:
        if col not in prediction_input.columns:
            prediction_input[col] = 0
    for col in categorical_features:
        if col not in prediction_input.columns:
            prediction_input[col] = "unknown"

    scores = pipeline.predict(
        prediction_input[numeric_features + categorical_features]
    )
    result = prediction_input
    result["congestion_score"] = [
        max(0, min(100, round(float(score), 1))) for score in scores
    ]
    result["congestion_level"] = result["congestion_score"].apply(congestion_level)
    return result


def predict_festival_and_nearby(festival: dict, nearby_places: pd.DataFrame) -> dict:
    festival = normalize_festival_period(festival)

    festival_rows = build_festival_prediction_rows(festival, nearby_places)
    festival_rows["target_type"] = "festival"
    festival_rows["place_category"] = "festival_site"
    festival_rows["distance_m"] = 0

    nearby_rows = build_nearby_place_prediction_rows(festival, nearby_places)
    if len(nearby_rows) > 0:
        nearby_rows["target_type"] = "nearby"

    model_bundle = load_model()
    festival_pred = predict_dataframe(festival_rows, model_bundle)
    nearby_pred = (
        predict_dataframe(nearby_rows, model_bundle)
        if len(nearby_rows) > 0
        else pd.DataFrame()
    )

    predictions = []
    for _, row in festival_pred.iterrows():
        item = {
            "date": row["date"],
            "day": f"{int(row['festival_day'])}일차",
            "time": row["time_label"],
            "festival_congestion": {
                "score": row["congestion_score"],
                "level": row["congestion_level"],
            },
            "nearby_1km_congestion": [],
        }

        if len(nearby_pred) > 0:
            subset = nearby_pred[
                (nearby_pred["date"] == row["date"])
                & (nearby_pred["hour"] == row["hour"])
            ]
            subset = subset.sort_values("congestion_score", ascending=False).head(20)
            for _, place in subset.iterrows():
                item["nearby_1km_congestion"].append(
                    {
                        "place_name": place.get("place_name", "주변 장소"),
                        "category": place.get("place_category", "unknown"),
                        "distance_m": round(float(place.get("distance_m", 0)), 1),
                        "score": place["congestion_score"],
                        "level": place["congestion_level"],
                    }
                )
        predictions.append(item)

    return {
        "festival_name": festival["festival_name"],
        "start_date": festival["start_date"],
        "end_date": festival["end_date"],
        "days": int(festival["days"]),
        "period": f"{festival['start_date']} ~ {festival['end_date']}",
        "predictions": predictions,
    }


NEARBY_PLACE_COLUMNS = ["place_name", "category", "distance_m"]


def load_nearby_places_for_festival(festival_id: str) -> pd.DataFrame:
    nearby_path = RAW_DIR / "nearby_places" / f"{festival_id}_nearby_1km.csv"
    if not nearby_path.exists():
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
    return pd.read_csv(nearby_path)


def demo() -> None:
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "eventstartdate": "20250801",
        "eventenddate": "20250803",
        "start_hour": 8,
        "end_hour": 24,
        "map_x": 128.9666,
        "map_y": 35.0475,
        "expected_total_visitors": 80000,
        "main_event_hour": 19,
        "temperature": 29,
        "rain_mm": 0,
    }
    nearby_places = pd.DataFrame(
        [
            {"place_name": "다대포해수욕장역 주변", "category": "교통", "distance_m": 300},
            {"place_name": "축제장 입구 상권", "category": "음식점", "distance_m": 180},
        ]
    )
    result = predict_festival_and_nearby(festival, nearby_places)

    print(json.dumps(result, ensure_ascii=False, indent=2)[:5000])
    print("\n... 출력이 길어 앞부분만 표시했습니다.")


if __name__ == "__main__":
    demo()
