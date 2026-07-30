"""혼잡도 예측 코드"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import re

import joblib
import pandas as pd

try:
    from .collect_bus_stops import (
        attach_bus_stop_profiles_to_prediction_rows,
    )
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
        TRANSPORT_CATEGORY_ALIASES,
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
    from collect_bus_stops import (
        attach_bus_stop_profiles_to_prediction_rows,
    )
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
        TRANSPORT_CATEGORY_ALIASES,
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


def _category_matches(value: object, aliases: tuple[str, ...]) -> bool:
    normalized = str(value or "").strip().lower()
    tokens = re.findall(r"[a-z0-9]+", normalized)
    for alias in aliases:
        normalized_alias = str(alias).strip().lower()
        if not normalized_alias:
            continue
        if any(ord(character) > 127 for character in normalized_alias):
            if normalized_alias in normalized:
                return True
            continue
        if normalized_alias == "station":
            if normalized == normalized_alias:
                return True
            continue
        alias_tokens = re.findall(r"[a-z0-9]+", normalized_alias)
        if not alias_tokens:
            continue
        width = len(alias_tokens)
        if any(
            tokens[index : index + width] == alias_tokens
            for index in range(len(tokens) - width + 1)
        ):
            return True
    return False


def _is_bus_stop_category(value: object) -> bool:
    normalized = re.sub(
        r"[\s_-]+",
        " ",
        str(value or "").strip().lower(),
    )
    return normalized in {
        "버스정류장",
        "버스 정류장",
        "bus stop",
    }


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
        lambda value: _category_matches(value, FOOD_CAFE_CATEGORY_ALIASES)
    )
    parking_mask = normalized_category.map(
        lambda value: _category_matches(value, PARKING_CATEGORY_ALIASES)
    )
    transport_mask = normalized_category.map(
        lambda value: _category_matches(value, TRANSPORT_CATEGORY_ALIASES)
    )
    transport_type = (
        model_input["transport_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        if "transport_type" in model_input
        else pd.Series("", index=model_input.index)
    )
    bus_stop_mask = transport_type.eq("bus_stop") | normalized_category.map(
        _is_bus_stop_category
    )
    model_input.loc[
        food_cafe_mask,
        "place_category",
    ] = FOOD_CAFE_MODEL_CATEGORY
    model_input.loc[
        parking_mask | transport_mask,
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
    result.loc[
        bus_stop_mask,
        "congestion_source",
    ] = "bus_boarding_profile_unavailable"

    target_type = (
        model_input["target_type"].fillna("").astype(str).str.strip().str.lower()
        if "target_type" in model_input
        else pd.Series("", index=model_input.index)
    )
    festival_mask = target_type.eq("festival") | normalized_category.eq(
        "festival_site"
    )
    supported_tree_mask = (
        festival_mask | (transport_mask & ~bus_stop_mask) | parking_mask
    )
    unsupported_mask = ~(
        festival_mask
        | food_cafe_mask
        | transport_mask
        | parking_mask
        | bus_stop_mask
    )
    result.loc[
        unsupported_mask,
        "congestion_source",
    ] = "unsupported_place_category"

    tree_mask = supported_tree_mask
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

    if "historical_bus_profile_score" in result:
        bus_profile_scores = pd.to_numeric(
            result["historical_bus_profile_score"],
            errors="coerce",
        )
        use_bus_profile = bus_stop_mask & bus_profile_scores.map(
            lambda value: pd.notna(value) and math.isfinite(float(value))
        )
        for index in result.index[use_bus_profile]:
            score = _bounded_congestion_score(bus_profile_scores.at[index])
            if score is None:
                continue
            result.at[index, "congestion_score"] = score
            result.at[index, "congestion_level"] = congestion_level(score)
            result.at[index, "congestion_measurement_type"] = "proxy"
            result.at[index, "congestion_source"] = (
                "bus_boarding_profile_20230731"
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
        use_live = (
            parking_mask
            & live_score_is_finite
            & live_is_fresh
            & same_slot
        )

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


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "nat", "<na>"} else None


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
    return _category_matches(category, aliases)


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


NEARBY_SUMMARY_SIGNAL_GROUPS = (
    {
        "signal_id": "food_cafe_area_activity",
        "label": "음식·카페 상권 활동",
        "matcher": "food_cafe",
    },
    {
        "signal_id": "transport_access",
        "label": "대중교통·주차 접근",
        "matcher": "transport_access",
    },
    {
        "signal_id": "parking_occupancy",
        "label": "주차 점유",
        "matcher": "parking_occupancy",
    },
)


def _matches_summary_signal(
    item: dict,
    matcher: object,
) -> bool:
    category = item.get("category")
    is_parking = _matches_nearby_category(
        category,
        PARKING_CATEGORY_ALIASES,
    )
    measurement_type = str(
        item.get("measurement_type") or ""
    ).strip().lower()
    if matcher == "food_cafe":
        return _matches_nearby_category(
            category,
            FOOD_CAFE_CATEGORY_ALIASES,
        )
    if matcher == "parking_occupancy":
        return is_parking and measurement_type == "observed"
    if matcher == "transport_access":
        if _matches_nearby_category(
            category,
            TRANSPORT_CATEGORY_ALIASES,
        ):
            return True
        return is_parking and measurement_type != "observed"
    return False


def _parking_capacity_aggregate(
    scored: list[tuple[dict, float]],
) -> tuple[float | None, list[tuple[dict, float]], dict[str, object]]:
    capacity_rows: list[tuple[dict, float]] = []
    occupied_total = 0.0
    capacity_total = 0.0
    for item, score in scored:
        try:
            occupied = float(item.get("occupied_spaces"))
            capacity = float(item.get("capacity"))
        except (TypeError, ValueError):
            continue
        if (
            not math.isfinite(occupied)
            or not math.isfinite(capacity)
            or occupied < 0
            or capacity <= 0
            or occupied > capacity
        ):
            continue
        occupied_total += occupied
        capacity_total += capacity
        capacity_rows.append((item, score))
    if not capacity_rows:
        return None, [], {}
    return (
        round(100 * occupied_total / capacity_total, 1),
        capacity_rows,
        {
            "occupied_spaces": round(occupied_total),
            "capacity": round(capacity_total),
        },
    )


def _summary_signal(
    nearby_items: list[dict],
    settings: dict[str, object],
) -> dict[str, object] | None:
    matched = [
        item
        for item in nearby_items
        if _matches_summary_signal(item, settings["matcher"])
    ]
    if not matched:
        return None

    scored = [
        (item, score)
        for item in matched
        if (score := _bounded_congestion_score(item.get("score"))) is not None
    ]
    used = scored
    selection = "mean_scored_places"
    signal_details: dict[str, object] = {}
    if settings["signal_id"] == "food_cafe_area_activity":
        selection = "shared_area_activity_profile"
    elif settings["signal_id"] == "transport_access":
        selection = "combined_transport_access_mean"
    elif settings["signal_id"] == "parking_occupancy":
        (
            capacity_score,
            capacity_rows,
            capacity_details,
        ) = _parking_capacity_aggregate(scored)
        if capacity_score is not None:
            average_score = capacity_score
            used = capacity_rows
            selection = "capacity_weighted_occupancy"
            signal_details.update(capacity_details)
        else:
            average_score = (
                round(sum(score for _, score in scored) / len(scored), 1)
                if scored
                else None
            )
            selection = "mean_observed_occupancy_score"
    if settings["signal_id"] != "parking_occupancy":
        average_score = (
            round(sum(score for _, score in used) / len(used), 1)
            if used
            else None
        )

    signal = {
        "signal_id": settings["signal_id"],
        "label": settings["label"],
        "place_count": len(matched),
        "scored_place_count": len(scored),
        "used_scored_place_count": len(used),
        "average_score": average_score,
        "level": (
            congestion_level(average_score)
            if average_score is not None
            else "정보 없음"
        ),
        "selection": selection,
        "sources": sorted(
            {
                str(item.get("source")).strip()
                for item, _ in used
                if str(item.get("source") or "").strip()
            }
        ),
        "measurement_types": sorted(
            {
                str(item.get("measurement_type")).strip()
                for item, _ in used
                if str(item.get("measurement_type") or "").strip()
            }
        ),
    }
    signal.update(signal_details)
    return signal


def build_nearby_congestion_summary(nearby_items: list[dict]) -> dict:
    """카테고리별 독립 신호를 동일 가중치로 집계합니다."""
    scored_place_count = sum(
        _bounded_congestion_score(item.get("score")) is not None
        for item in nearby_items
    )
    signals = [
        signal
        for settings in NEARBY_SUMMARY_SIGNAL_GROUPS
        if (signal := _summary_signal(nearby_items, settings)) is not None
    ]
    available_signals = [
        signal
        for signal in signals
        if signal["average_score"] is not None
    ]
    average_score = (
        round(
            sum(float(signal["average_score"]) for signal in available_signals)
            / len(available_signals),
            1,
        )
        if available_signals
        else None
    )
    return {
        "radius_m": MAX_NEARBY_DISTANCE_M,
        "place_count": len(nearby_items),
        "scored_place_count": scored_place_count,
        "unscored_place_count": len(nearby_items) - scored_place_count,
        "average_score": average_score,
        "level": (
            congestion_level(average_score)
            if average_score is not None
            else "정보 없음"
        ),
        "aggregation_method": "equal_weighted_independent_signals",
        "aggregation_description": (
            "음식·카페 상권 활동, 교통 접근, 실제 주차 점유 중 "
            "사용 가능한 독립 신호를 각각 같은 가중치로 집계"
        ),
        "signal_count": len(available_signals),
        "composite_signal_count": len(available_signals),
        "signal_coverage": {
            "available_signal_count": len(available_signals),
            "possible_signal_count": len(NEARBY_SUMMARY_SIGNAL_GROUPS),
            "coverage_ratio": round(
                len(available_signals)
                / len(NEARBY_SUMMARY_SIGNAL_GROUPS),
                3,
            ),
            "available_signal_ids": [
                str(signal["signal_id"])
                for signal in available_signals
            ],
            "missing_signal_ids": [
                str(settings["signal_id"])
                for settings in NEARBY_SUMMARY_SIGNAL_GROUPS
                if settings["signal_id"]
                not in {
                    signal["signal_id"]
                    for signal in available_signals
                }
            ],
        },
        "signals": signals,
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
        item["distance_source"] = "coordinate_recalculated"
        item["distance_verified"] = True
    else:
        item["distance_source"] = "provided_distance"
        item["distance_verified"] = False
    for field in (
        "transport_type",
        "stop_id",
        "ars_no",
        "stop_type",
        "route_numbers",
    ):
        value = _optional_text(place.get(field))
        if value is not None:
            item[field] = value
    place_source = _optional_text(place.get("source"))
    if place_source is not None:
        item["place_source"] = place_source
    place_url = _optional_text(place.get("place_url"))
    if place_url is not None:
        item["place_url"] = place_url
    recommendation_eligible = place.get("recommendation_eligible")
    if pd.notna(recommendation_eligible):
        item["recommendation_eligible"] = (
            recommendation_eligible is True
            or str(recommendation_eligible).strip().lower()
            in {"1", "true", "yes"}
        )
    for field in (
        "recommendation_eligibility_source",
        "recommendation_eligibility_basis",
    ):
        value = _optional_text(place.get(field))
        if value is not None:
            item[field] = value
    if item["measurement_type"] == "observed":
        observed_at = _optional_text(place.get("live_observed_at"))
        if observed_at is not None:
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


EARTH_RADIUS_M = 6_371_008.8
NEARBY_PASSTHROUGH_FIELDS = (
    "recommendation_eligible",
    "recommendation_eligibility_source",
    "recommendation_eligibility_basis",
    "transport_type",
    "stop_id",
    "ars_no",
    "stop_type",
    "route_numbers",
    "historical_profile_available",
    "source",
    "historical_bus_profile_score",
)


def _coordinate_is_present(value: object) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() not in {"", "nan", "none", "<na>"}


def _validated_coordinate(
    value: object,
    *,
    field: str,
    limit: float,
) -> float:
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field}는 유효한 좌표여야 합니다.") from None
    if not math.isfinite(coordinate) or not -limit <= coordinate <= limit:
        raise ValueError(
            f"{field}는 {-limit:g}~{limit:g} 범위여야 합니다."
        )
    return coordinate


def _haversine_distance_m(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    lat1 = math.radians(latitude1)
    lat2 = math.radians(latitude2)
    delta_latitude = math.radians(latitude2 - latitude1)
    delta_longitude = math.radians(longitude2 - longitude1)
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_longitude / 2) ** 2
    )
    value = min(1.0, max(0.0, value))
    return EARTH_RADIUS_M * 2 * math.atan2(
        math.sqrt(value),
        math.sqrt(1 - value),
    )


def _recalculate_coordinate_distances(
    nearby_places: pd.DataFrame,
    *,
    festival_longitude: float,
    festival_latitude: float,
) -> pd.DataFrame:
    """Recalculate coordinate-backed distances and discard out-of-radius rows."""
    if nearby_places.empty:
        return nearby_places.copy()

    result = nearby_places.copy()
    if "distance_m" in result:
        result["distance_m"] = pd.to_numeric(
            result["distance_m"],
            errors="coerce",
        ).astype(float)
    keep_indexes: list[object] = []
    for index, place in result.iterrows():
        longitude_value = place.get("map_x")
        latitude_value = place.get("map_y")
        has_longitude = _coordinate_is_present(longitude_value)
        has_latitude = _coordinate_is_present(latitude_value)
        if not has_longitude and not has_latitude:
            keep_indexes.append(index)
            continue
        if has_longitude != has_latitude:
            raise ValueError("주변 장소의 map_x와 map_y는 함께 제공해야 합니다.")

        longitude = _validated_coordinate(
            longitude_value,
            field="주변 장소 map_x",
            limit=180,
        )
        latitude = _validated_coordinate(
            latitude_value,
            field="주변 장소 map_y",
            limit=90,
        )
        distance = _haversine_distance_m(
            festival_latitude,
            festival_longitude,
            latitude,
            longitude,
        )
        if distance <= MAX_NEARBY_DISTANCE_M:
            result.at[index, "distance_m"] = round(distance, 1)
            keep_indexes.append(index)
    return result.loc[keep_indexes].reset_index(drop=True)


def _attach_nearby_passthrough_fields(
    prediction_rows: pd.DataFrame,
    nearby_places: pd.DataFrame,
) -> pd.DataFrame:
    if prediction_rows.empty or nearby_places.empty:
        return prediction_rows
    if len(prediction_rows) % len(nearby_places) != 0:
        raise ValueError("주변 장소 예측 행과 장소 메타데이터 수가 맞지 않습니다.")

    result = prediction_rows.copy()
    slot_count = len(prediction_rows) // len(nearby_places)
    for field in NEARBY_PASSTHROUGH_FIELDS:
        if field in nearby_places:
            result[field] = (
                nearby_places[field]
                .reset_index(drop=True)
                .repeat(slot_count)
                .reset_index(drop=True)
            )
    return result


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
    nearby_places = _recalculate_coordinate_distances(
        nearby_places,
        festival_longitude=map_x,
        festival_latitude=map_y,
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
        nearby_rows = _attach_nearby_passthrough_fields(
            nearby_rows,
            nearby_places,
        )
        if {"stop_id", "transport_type"}.issubset(nearby_rows.columns):
            try:
                nearby_rows = attach_bus_stop_profiles_to_prediction_rows(
                    nearby_rows,
                    str(festival["festival_id"]),
                )
            except FileNotFoundError:
                # 위치 목록은 계속 반환하되 과거 승하차 점수만 정보 없음으로 둡니다.
                pass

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
