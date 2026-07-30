"""혼잡도 예측 코드"""

from __future__ import annotations

from functools import lru_cache
import json
import math

import joblib
import pandas as pd

try:
    from .config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CURRENT_FESTIVAL_AREA_NAMES,
        FOOD_CAFE_CATEGORY_ALIASES,
        FOOD_CAFE_MODEL_CATEGORY,
        MAX_FESTIVAL_DAYS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        MAX_WEATHER_ITEMS,
        MODEL_PATH,
        MODEL_SCHEMA_VERSION,
        PARKING_CATEGORY_ALIASES,
        RAW_DIR,
        TRANSPORT_MODEL_CATEGORY,
        validate_supported_festival,
    )
    from .features import (
        build_festival_prediction_rows,
        build_nearby_place_prediction_rows,
        congestion_level,
        normalize_festival_period,
    )
except ImportError:
    from config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CURRENT_FESTIVAL_AREA_NAMES,
        FOOD_CAFE_CATEGORY_ALIASES,
        FOOD_CAFE_MODEL_CATEGORY,
        MAX_FESTIVAL_DAYS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        MAX_WEATHER_ITEMS,
        MODEL_PATH,
        MODEL_SCHEMA_VERSION,
        PARKING_CATEGORY_ALIASES,
        RAW_DIR,
        TRANSPORT_MODEL_CATEGORY,
        validate_supported_festival,
    )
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
    bundle = joblib.load(MODEL_PATH)
    schema_version = bundle.get("schema_version")
    if schema_version != MODEL_SCHEMA_VERSION:
        raise ValueError(
            "저장 모델 형식이 현재 코드와 맞지 않습니다. "
            "`python -m src.train_model`로 모델을 다시 학습하세요."
        )
    return bundle


def _bounded_congestion_score(value: object) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return max(0.0, min(100.0, round(score, 1)))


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

    model_input = prediction_input.copy()
    normalized_category = (
        model_input["place_category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    food_cafe_mask = normalized_category.map(
        lambda value: any(
            alias in value for alias in FOOD_CAFE_CATEGORY_ALIASES
        )
    )
    parking_mask = normalized_category.map(
        lambda value: any(
            alias in value for alias in PARKING_CATEGORY_ALIASES
        )
    )
    model_input.loc[
        food_cafe_mask,
        "place_category",
    ] = FOOD_CAFE_MODEL_CATEGORY
    model_input.loc[
        parking_mask,
        "place_category",
    ] = TRANSPORT_MODEL_CATEGORY
    for column in AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES:
        if column in model_input.columns:
            model_input.loc[food_cafe_mask, column] = pd.NA

    result = prediction_input
    result["congestion_score"] = float("nan")
    result["congestion_level"] = "정보 없음"
    result["congestion_measurement_type"] = "unavailable"
    result["congestion_source"] = "no_supported_congestion_data"
    result["congestion_confidence"] = "none"
    result.loc[
        food_cafe_mask,
        "congestion_source",
    ] = "area_activity_profile_unavailable"
    result.loc[
        parking_mask,
        "congestion_source",
    ] = "fresh_live_parking_required"

    tree_mask = ~food_cafe_mask
    if tree_mask.any():
        scores = pipeline.predict(
            model_input.loc[
                tree_mask,
                numeric_features + categorical_features,
            ]
        )
        for index, raw_score in zip(
            result.index[tree_mask],
            scores,
            strict=True,
        ):
            score = _bounded_congestion_score(raw_score)
            if score is None:
                continue
            result.at[index, "congestion_score"] = score
            result.at[index, "congestion_level"] = congestion_level(score)
            result.at[
                index,
                "congestion_measurement_type",
            ] = "predicted"
            result.at[
                index,
                "congestion_source",
            ] = "festival_congestion_model"
            result.at[index, "congestion_confidence"] = "low"
    predicted_parking = parking_mask & result["congestion_score"].notna()
    result.loc[
        predicted_parking,
        "congestion_measurement_type",
    ] = "proxy"
    result.loc[
        predicted_parking,
        "congestion_source",
    ] = "transport_access_proxy"

    area_profile = model_bundle.get("food_cafe_area_profile", {})
    area_names = model_bundle.get(
        "food_cafe_area_names",
        CURRENT_FESTIVAL_AREA_NAMES,
    )
    if (
        model_bundle.get("food_cafe_prediction_method")
        == "festival_hour_historical_profile"
        and isinstance(area_profile, dict)
        and isinstance(area_names, dict)
        and food_cafe_mask.any()
    ):
        for index in result.index[food_cafe_mask]:
            festival_id = str(result.at[index, "festival_id"])
            source_area_name = area_names.get(festival_id)
            festival_profile = area_profile.get(
                festival_id,
                {},
            )
            if not isinstance(festival_profile, dict) or not source_area_name:
                continue
            area_hour_profile = festival_profile.get(
                source_area_name,
                {},
            )
            if not isinstance(area_hour_profile, dict):
                continue
            hour = int(result.at[index, "hour"])
            profile_score = area_hour_profile.get(
                hour,
                area_hour_profile.get(str(hour)),
            )
            if profile_score is None:
                continue
            score = _bounded_congestion_score(profile_score)
            if score is None:
                continue
            result.at[index, "congestion_score"] = score
            result.at[index, "congestion_level"] = congestion_level(score)
            result.at[index, "congestion_measurement_type"] = "predicted"
            result.at[index, "congestion_source"] = (
                "busan_area_activity_profile"
            )
            result.at[index, "congestion_confidence"] = "low"

    if {
        "live_congestion_score",
        "live_is_fresh",
        "live_observed_at",
    }.issubset(result.columns):
        live_score = pd.to_numeric(
            result["live_congestion_score"],
            errors="coerce",
        )
        live_time = pd.to_datetime(
            result["live_observed_at"],
            errors="coerce",
        )
        live_is_fresh = result["live_is_fresh"].map(
            lambda value: (
                value is True
                or str(value).strip().lower() in {"1", "true", "yes"}
            )
        )
        same_slot = (
            live_time.notna()
            & result["date"].astype(str).eq(live_time.dt.strftime("%Y-%m-%d"))
            & pd.to_numeric(result["hour"], errors="coerce").eq(live_time.dt.hour)
        )
        live_score_is_finite = live_score.map(
            lambda value: pd.notna(value) and math.isfinite(float(value))
        )
        use_live = live_score_is_finite & live_is_fresh & same_slot

        result.loc[use_live, "congestion_score"] = (
            live_score.loc[use_live].clip(0, 100).round(1)
        )
        result.loc[use_live, "congestion_level"] = result.loc[
            use_live,
            "congestion_score",
        ].apply(congestion_level)
        result.loc[use_live, "congestion_measurement_type"] = "observed"
        if "live_congestion_source" in result:
            result.loc[use_live, "congestion_source"] = result.loc[
                use_live,
                "live_congestion_source",
            ]
        if "live_confidence" in result:
            result.loc[use_live, "congestion_confidence"] = result.loc[
                use_live,
                "live_confidence",
            ]
    return result


def _optional_coordinate(value: object) -> float | None:
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        return None
    return round(coordinate, 7) if math.isfinite(coordinate) else None


NEARBY_CATEGORY_GROUPS = {
    "restaurants": {
        "label": "음식점",
        "aliases": ("음식", "음식점", "restaurant", "fd6"),
    },
    "cafes": {
        "label": "카페",
        "aliases": ("카페", "cafe", "ce7"),
    },
    "parking_lots": {
        "label": "주차장",
        "aliases": ("주차", "주차장", "parking", "pk6"),
    },
}


def _matches_nearby_category(category: object, aliases: tuple[str, ...]) -> bool:
    normalized = str(category or "").strip().lower()
    return any(alias in normalized for alias in aliases)


def build_nearby_category_congestion(
    nearby_items: list[dict],
    *,
    place_limit: int | None = 10,
) -> dict[str, dict]:
    """음식점·카페·주차장의 평균 혼잡도와 장소 목록을 구성합니다."""
    result = {}
    for key, settings in NEARBY_CATEGORY_GROUPS.items():
        matched = [
            item
            for item in nearby_items
            if _matches_nearby_category(
                item.get("category"),
                settings["aliases"],
            )
        ]
        scored = [
            (item, _bounded_congestion_score(item.get("score")))
            for item in matched
        ]
        scored = [
            (item, score)
            for item, score in scored
            if score is not None
        ]
        matched = sorted(
            matched,
            key=lambda item: (
                _bounded_congestion_score(item.get("score")) is not None,
                _bounded_congestion_score(item.get("score")) or -1.0,
            ),
            reverse=True,
        )
        if scored:
            average_score = round(
                sum(score for _, score in scored) / len(scored),
                1,
            )
            level = congestion_level(average_score)
        else:
            average_score = None
            level = "정보 없음"

        result[key] = {
            "category": settings["label"],
            "place_count": len(matched),
            "average_score": average_score,
            "level": level,
            "places": (
                matched
                if place_limit is None
                else matched[:place_limit]
            ),
        }
    return result


def build_nearby_congestion_summary(nearby_items: list[dict]) -> dict:
    """반경 1km 안의 전체 주변 장소 혼잡도를 요약합니다."""
    if not nearby_items:
        return {
            "radius_m": MAX_NEARBY_DISTANCE_M,
            "place_count": 0,
            "average_score": None,
            "level": "정보 없음",
        }

    scores = [
        score
        for item in nearby_items
        if (score := _bounded_congestion_score(item.get("score")))
        is not None
    ]
    if not scores:
        return {
            "radius_m": MAX_NEARBY_DISTANCE_M,
            "place_count": len(nearby_items),
            "average_score": None,
            "level": "정보 없음",
        }
    average_score = round(sum(scores) / len(scores), 1)
    return {
        "radius_m": MAX_NEARBY_DISTANCE_M,
        "place_count": len(nearby_items),
        "average_score": average_score,
        "level": congestion_level(average_score),
    }


def _nearby_prediction_item(place: pd.Series) -> dict:
    score = _bounded_congestion_score(place.get("congestion_score"))
    item = {
        "place_name": place.get("place_name", "주변 장소"),
        "category": place.get("place_category", "unknown"),
        "distance_m": round(float(place.get("distance_m", 0)), 1),
        "score": score,
        "level": (
            place["congestion_level"]
            if score is not None
            else "정보 없음"
        ),
        "measurement_type": place.get(
            "congestion_measurement_type",
            "predicted",
        ),
        "source": place.get(
            "congestion_source",
            "festival_congestion_model",
        ),
        "confidence": place.get("congestion_confidence", "low"),
    }
    longitude = _optional_coordinate(place.get("map_x"))
    latitude = _optional_coordinate(place.get("map_y"))
    if longitude is not None and latitude is not None:
        item["longitude"] = longitude
        item["latitude"] = latitude
    place_url = str(place.get("place_url") or "").strip()
    if place_url and place_url.lower() not in {"nan", "<na>"}:
        item["place_url"] = place_url
    if item["measurement_type"] == "observed":
        observed_at = str(place.get("live_observed_at") or "").strip()
        if observed_at and observed_at.lower() not in {"nan", "nat", "<na>"}:
            item["observed_at"] = observed_at
        age_seconds = place.get("live_age_seconds")
        if pd.notna(age_seconds):
            item["freshness_seconds"] = max(0, round(float(age_seconds)))
        for source_field, response_field in (
            ("parking_occupied", "occupied_spaces"),
            ("parking_available", "available_spaces"),
            ("parking_capacity", "capacity"),
        ):
            value = place.get(source_field)
            if pd.notna(value):
                item[response_field] = max(0, round(float(value)))
    return item


def build_arrival_recommendations(
    festival_predictions: pd.DataFrame,
    main_event_hour: int,
) -> list[dict]:
    """일차별로 주요 행사 전에 도착하기 좋은 저혼잡 시간대를 선택합니다."""
    if festival_predictions.empty:
        return []

    recommendations = []
    for _, daily_rows in festival_predictions.groupby("date", sort=False):
        daily_rows = daily_rows.sort_values("hour")
        preferred_rows = daily_rows[
            daily_rows["hour"].between(
                max(0, main_event_hour - 3),
                main_event_hour - 1,
            )
        ]

        if not preferred_rows.empty:
            candidates = preferred_rows
            reason = (
                "주요 행사 1~3시간 전 시간대 중 예상 혼잡도가 가장 낮습니다."
            )
        else:
            candidates = daily_rows[daily_rows["hour"] <= main_event_hour]
            if candidates.empty:
                candidates = daily_rows
            reason = (
                "주요 행사 1~3시간 전 예측이 없어 이용 가능한 시간 중 "
                "예상 혼잡도가 가장 낮은 시간을 선택했습니다."
            )

        best = candidates.sort_values(
            ["congestion_score", "hour"],
            ascending=[True, False],
        ).iloc[0]
        hour = int(best["hour"])
        recommendations.append(
            {
                "date": best["date"],
                "day": f"{int(best['festival_day'])}일차",
                "recommended_arrival_time": f"{hour:02d}:00",
                "recommended_arrival_window": best["time_label"],
                "main_event_time": f"{main_event_hour:02d}:00",
                "expected_congestion": {
                    "score": best["congestion_score"],
                    "level": best["congestion_level"],
                },
                "reason": reason,
            }
        )
    return recommendations


def predict_festival_and_nearby(
    festival: dict,
    nearby_places: pd.DataFrame,
    *,
    include_route_candidates: bool = False,
    include_all_nearby: bool = False,
    target_date: str | None = None,
    target_hour: int | None = None,
    max_nearby_places: int | None = MAX_NEARBY_PLACES,
) -> dict:
    festival = normalize_festival_period(festival)
    validate_supported_festival(
        str(festival["festival_id"]),
        str(festival["festival_name"]),
    )
    if int(festival["days"]) > MAX_FESTIVAL_DAYS:
        raise ValueError(f"축제 기간은 최대 {MAX_FESTIVAL_DAYS}일까지 지원합니다.")
    start_hour = int(festival.get("start_hour", 8))
    end_hour = int(festival.get("end_hour", 24))
    main_event_hour = int(festival.get("main_event_hour", 19))
    if start_hour >= end_hour:
        raise ValueError("end_hour는 start_hour보다 커야 합니다.")
    if not start_hour <= main_event_hour < end_hour:
        raise ValueError(
            "main_event_hour는 start_hour 이상, end_hour 미만이어야 합니다."
        )
    map_x = float(festival["map_x"])
    map_y = float(festival["map_y"])
    if not -180 <= map_x <= 180:
        raise ValueError("map_x는 -180~180 범위의 경도여야 합니다.")
    if not -90 <= map_y <= 90:
        raise ValueError("map_y는 -90~90 범위의 위도여야 합니다.")
    if (
        max_nearby_places is not None
        and len(nearby_places) > max_nearby_places
    ):
        raise ValueError(
            f"주변 장소는 최대 {max_nearby_places}개까지 지원합니다."
        )
    if "distance_m" in nearby_places.columns:
        distances = pd.to_numeric(nearby_places["distance_m"], errors="coerce")
        invalid_distance = distances.isna() | ~distances.between(
            0,
            MAX_NEARBY_DISTANCE_M,
        )
        if invalid_distance.any():
            raise ValueError(
                f"주변 장소 거리는 0~{MAX_NEARBY_DISTANCE_M}m 범위여야 합니다."
            )
    weather_items = festival.get("weather_by_hour") or festival.get("hourly_weather") or []
    if len(weather_items) > MAX_WEATHER_ITEMS:
        raise ValueError(
            f"시간별 날씨는 최대 {MAX_WEATHER_ITEMS}개까지 지원합니다."
        )

    festival_rows = build_festival_prediction_rows(
        festival,
        nearby_places,
        target_date=target_date,
        target_hour=target_hour,
    )
    if festival_rows.empty:
        raise ValueError("요청한 날짜와 시간대가 축제 예측 범위에 없습니다.")
    festival_rows["target_type"] = "festival"
    festival_rows["place_category"] = "festival_site"
    festival_rows["distance_m"] = 0

    nearby_rows = build_nearby_place_prediction_rows(
        festival,
        nearby_places,
        target_date=target_date,
        target_hour=target_hour,
    )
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
            "nearby_1km_summary": build_nearby_congestion_summary([]),
            "nearby_1km_category_congestion": build_nearby_category_congestion(
                [],
                place_limit=None if include_all_nearby else 10,
            ),
        }

        if len(nearby_pred) > 0:
            subset = nearby_pred[
                (nearby_pred["date"] == row["date"])
                & (nearby_pred["hour"] == row["hour"])
            ]
            subset = subset.sort_values("congestion_score", ascending=False)
            nearby_items = [
                _nearby_prediction_item(place)
                for _, place in subset.iterrows()
            ]
            item["nearby_1km_congestion"] = (
                nearby_items
                if include_all_nearby
                else nearby_items[:20]
            )
            item["nearby_1km_summary"] = build_nearby_congestion_summary(
                nearby_items
            )
            item["nearby_1km_category_congestion"] = (
                build_nearby_category_congestion(
                    nearby_items,
                    place_limit=None if include_all_nearby else 10,
                )
            )
            if include_route_candidates:
                item["_route_candidates"] = nearby_items
        predictions.append(item)

    return {
        "festival_name": festival["festival_name"],
        "festival_location": {
            "longitude": map_x,
            "latitude": map_y,
        },
        "start_date": festival["start_date"],
        "end_date": festival["end_date"],
        "days": int(festival["days"]),
        "period": f"{festival['start_date']} ~ {festival['end_date']}",
        "arrival_recommendations": build_arrival_recommendations(
            festival_pred,
            main_event_hour,
        ),
        "predictions": predictions,
    }


NEARBY_PLACE_COLUMNS = ["place_name", "category", "distance_m"]


def load_nearby_places_for_festival(festival_id: str) -> pd.DataFrame:
    nearby_path = RAW_DIR / "nearby_places" / f"{festival_id}_nearby_1km.csv"
    if not nearby_path.exists():
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
    return pd.read_csv(nearby_path)


def demo() -> None:
    festival_master_path = RAW_DIR / "festival_master.csv"
    if not festival_master_path.exists():
        raise FileNotFoundError(f"축제 기준 파일이 없습니다: {festival_master_path}")

    festival_master = pd.read_csv(festival_master_path)
    if festival_master.empty:
        raise ValueError(f"축제 기준 파일이 비어 있습니다: {festival_master_path}")

    festival = festival_master.iloc[0].dropna().to_dict()
    validate_supported_festival(
        str(festival["festival_id"]),
        str(festival["festival_name"]),
    )
    nearby_places = load_nearby_places_for_festival(str(festival["festival_id"]))
    result = predict_festival_and_nearby(festival, nearby_places)

    print(json.dumps(result, ensure_ascii=False, indent=2)[:5000])
    print("\n... 출력이 길어 앞부분만 표시했습니다.")


if __name__ == "__main__":
    demo()
