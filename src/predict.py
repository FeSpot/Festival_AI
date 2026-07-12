"""혼잡도 예측 코드"""

from __future__ import annotations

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


def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "학습된 모델이 없습니다. 먼저 `python src/train_model.py`를 실행하세요."
        )
    return joblib.load(MODEL_PATH)


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    model_bundle = load_model()
    pipeline = model_bundle["pipeline"]
    numeric_features = model_bundle["numeric_features"]
    categorical_features = model_bundle["categorical_features"]

    for col in numeric_features:
        if col not in df.columns:
            df[col] = 0
    for col in categorical_features:
        if col not in df.columns:
            df[col] = "unknown"

    scores = pipeline.predict(df[numeric_features + categorical_features])
    result = df.copy()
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

    festival_pred = predict_dataframe(festival_rows)
    nearby_pred = predict_dataframe(nearby_rows) if len(nearby_rows) > 0 else pd.DataFrame()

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
    festivals = pd.read_csv(RAW_DIR / "festival_master.csv")
    festival = festivals.iloc[0].to_dict()

    nearby_places = load_nearby_places_for_festival(str(festival.get("festival_id", "")))
    result = predict_festival_and_nearby(festival, nearby_places)

    print(json.dumps(result, ensure_ascii=False, indent=2)[:5000])
    print("\n... 출력이 길어 앞부분만 표시했습니다.")


if __name__ == "__main__":
    demo()
