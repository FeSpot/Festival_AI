"""FastAPI 예측 서버"""

from __future__ import annotations

import math
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

try:
    from .config import (
        MAX_FESTIVAL_DAYS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        MAX_WEATHER_ITEMS,
        SUPPORTED_FESTIVALS,
        validate_supported_festival,
    )
    from .features import parse_festival_date, parse_timestamp, normalize_festival_period
    from .live_data import build_live_prediction_input
    from .predict import predict_festival_and_nearby
    from .routing import (
        RoutingProvider,
        configured_provider_name,
        estimate_route_segment,
        haversine_distance_m,
        route_point_from_mapping,
    )
except ImportError:
    from config import (
        MAX_FESTIVAL_DAYS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        MAX_WEATHER_ITEMS,
        SUPPORTED_FESTIVALS,
        validate_supported_festival,
    )
    from features import parse_festival_date, parse_timestamp, normalize_festival_period
    from live_data import build_live_prediction_input
    from predict import predict_festival_and_nearby
    from routing import (
        RoutingProvider,
        configured_provider_name,
        estimate_route_segment,
        haversine_distance_m,
        route_point_from_mapping,
    )


app = FastAPI(title="Festival Congestion AI", version="0.1.0")


class NearbyPlace(BaseModel):
    place_name: str = Field(json_schema_extra={"example": "다대포해수욕장역 주변"})
    category: str = Field(json_schema_extra={"example": "교통"})
    distance_m: float = Field(
        ge=0,
        le=MAX_NEARBY_DISTANCE_M,
        json_schema_extra={"example": 300},
    )
    map_x: float | None = Field(
        default=None,
        ge=-180,
        le=180,
        description="장소 경도",
        json_schema_extra={"example": 129.1585},
    )
    map_y: float | None = Field(
        default=None,
        ge=-90,
        le=90,
        description="장소 위도",
        json_schema_extra={"example": 35.1631},
    )
    place_url: str | None = Field(
        default=None,
        description="최신 장소 정보를 확인할 수 있는 지도 상세 링크",
        json_schema_extra={"example": "https://place.map.kakao.com/1"},
    )
    recommendation_eligible: bool = Field(
        default=False,
        description=(
            "주차장일 때 축제 일반 관람객 이용이 검증됐는지 여부입니다. "
            "검증되지 않은 주차장은 1km 혼잡도에서 제외됩니다."
        ),
    )

    @model_validator(mode="after")
    def require_coordinate_pair(self) -> "NearbyPlace":
        if (self.map_x is None) != (self.map_y is None):
            raise ValueError("map_x와 map_y는 함께 입력해야 합니다.")
        return self


class HourlyWeather(BaseModel):
    date: str | None = Field(default=None, json_schema_extra={"example": "2025-08-01"})
    timestamp: str | None = Field(
        default=None,
        json_schema_extra={"example": "2025-08-01T19:00:00"},
    )
    hour: int | None = Field(default=None, ge=0, le=23, json_schema_extra={"example": 19})
    temperature: float = Field(json_schema_extra={"example": 28.5})
    rain_mm: float = Field(default=0, ge=0, json_schema_extra={"example": 0})

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is not None:
            parse_festival_date(value, "weather_by_hour.date")
        return value

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: str | None) -> str | None:
        if value is not None:
            parse_timestamp(value)
        return value

    @model_validator(mode="after")
    def require_datetime_key(self) -> "HourlyWeather":
        if self.timestamp:
            return self
        if self.date and self.hour is not None:
            return self
        raise ValueError("weather_by_hour 항목은 timestamp 또는 date+hour가 필요합니다.")


class VisitPlanSelection(BaseModel):
    """주차·대중교통은 단일 선택, 음식점·카페는 복수 선택합니다."""

    arrival_mode: Literal["parking", "public_transport"] | None = Field(
        default=None,
        description="주차장과 대중교통 중 하나만 선택할 수 있습니다.",
        json_schema_extra={"example": "public_transport"},
    )
    stops: list[Literal["restaurant", "cafe"]] = Field(
        default_factory=list,
        max_length=2,
        description="음식점과 카페는 동시에 선택할 수 있습니다.",
        json_schema_extra={"example": ["restaurant", "cafe"]},
    )
    travel_mode: Literal[
        "walking",
        "bicycle",
        "public_transport",
        "driving",
    ] | None = Field(
        default=None,
        description=(
            "선택 장소 사이의 이동수단입니다. 생략하면 행사장 주변 동선에 "
            "맞춰 walking을 사용합니다."
        ),
        json_schema_extra={"example": "walking"},
    )

    @field_validator("stops")
    @classmethod
    def reject_duplicate_stops(
        cls,
        value: list[Literal["restaurant", "cafe"]],
    ) -> list[Literal["restaurant", "cafe"]]:
        if len(value) != len(set(value)):
            raise ValueError("음식점과 카페는 각각 한 번만 선택할 수 있습니다.")
        return value


class PredictionRequest(BaseModel):
    festival_id: str = Field(json_schema_extra={"example": "busan_sea_festival"})
    festival_name: str = Field(json_schema_extra={"example": "부산바다축제"})
    eventstartdate: str | None = Field(default=None, json_schema_extra={"example": "20250801"})
    eventenddate: str | None = Field(default=None, json_schema_extra={"example": "20250803"})
    start_date: str | None = Field(default=None, json_schema_extra={"example": "2025-08-01"})
    end_date: str | None = Field(default=None, json_schema_extra={"example": "2025-08-03"})
    days: int | None = Field(
        default=None,
        ge=1,
        le=MAX_FESTIVAL_DAYS,
        json_schema_extra={"example": 3},
    )
    start_hour: int = Field(default=8, ge=0, le=23, json_schema_extra={"example": 8})
    end_hour: int = Field(default=24, ge=1, le=24, json_schema_extra={"example": 24})
    map_x: float = Field(
        ge=-180,
        le=180,
        json_schema_extra={"example": 128.9666},
    )
    map_y: float = Field(
        ge=-90,
        le=90,
        json_schema_extra={"example": 35.0475},
    )
    expected_total_visitors: int = Field(
        default=50000,
        ge=1,
        json_schema_extra={"example": 80000},
    )
    main_event_hour: int = Field(default=19, ge=0, le=23, json_schema_extra={"example": 19})
    temperature: float = Field(default=28, json_schema_extra={"example": 29})
    rain_mm: float = Field(default=0, ge=0, json_schema_extra={"example": 0})
    weather_by_hour: list[HourlyWeather] = Field(
        default_factory=list,
        max_length=MAX_WEATHER_ITEMS,
    )
    nearby_places: list[NearbyPlace] = Field(max_length=MAX_NEARBY_PLACES)

    @model_validator(mode="after")
    def require_period(self) -> "PredictionRequest":
        validate_supported_festival(self.festival_id, self.festival_name)
        if not self.start_date and not self.eventstartdate:
            raise ValueError("start_date 또는 eventstartdate 중 하나는 필요합니다.")
        if not self.eventenddate and not self.end_date and not self.days:
            raise ValueError("eventenddate, end_date, days 중 하나는 필요합니다.")
        if self.start_hour >= self.end_hour:
            raise ValueError("end_hour는 start_hour보다 커야 합니다.")
        if not self.start_hour <= self.main_event_hour < self.end_hour:
            raise ValueError(
                "main_event_hour는 start_hour 이상, end_hour 미만이어야 합니다."
            )

        normalized_period = normalize_festival_period(
            self.model_dump(exclude={"nearby_places"}, exclude_none=True)
        )
        if normalized_period["days"] > MAX_FESTIVAL_DAYS:
            raise ValueError(
                f"축제 기간은 최대 {MAX_FESTIVAL_DAYS}일까지 지원합니다."
            )

        weather_keys: set[tuple[str, int]] = set()
        period_start = parse_festival_date(normalized_period["start_date"])
        period_end = parse_festival_date(normalized_period["end_date"])
        for item in self.weather_by_hour:
            if item.timestamp:
                parsed = parse_timestamp(item.timestamp)
                key = (parsed.strftime("%Y-%m-%d"), parsed.hour)
            else:
                parsed = parse_festival_date(item.date, "weather_by_hour.date")
                key = (parsed.strftime("%Y-%m-%d"), int(item.hour))
            if not period_start.date() <= parsed.date() <= period_end.date():
                raise ValueError(
                    f"weather_by_hour 날짜가 축제 기간을 벗어났습니다: {key[0]}"
                )
            if not self.start_hour <= key[1] < self.end_hour:
                raise ValueError(
                    f"weather_by_hour 시간이 운영 시간을 벗어났습니다: "
                    f"{key[1]:02d}:00"
                )
            if key in weather_keys:
                raise ValueError(
                    f"weather_by_hour에 중복된 날짜와 시간이 있습니다: "
                    f"{key[0]} {key[1]:02d}:00"
                )
            weather_keys.add(key)
        return self


class AutoPredictionRequest(BaseModel):
    festival_id: str = Field(json_schema_extra={"example": "busan_sea_festival"})
    force_refresh: bool = Field(
        default=False,
        description="캐시가 최신이어도 외부 API 갱신을 시도합니다.",
    )

    @field_validator("festival_id")
    @classmethod
    def validate_festival_id(cls, value: str) -> str:
        if value not in SUPPORTED_FESTIVALS:
            supported_ids = ", ".join(SUPPORTED_FESTIVALS)
            raise ValueError(
                f"지원하지 않는 festival_id입니다: {value}. 지원 ID: {supported_ids}"
            )
        return value


class TimePredictionRequest(BaseModel):
    festival_id: str = Field(json_schema_extra={"example": "busan_sea_festival"})
    date: str = Field(json_schema_extra={"example": "2026-08-07"})
    time: str = Field(
        description="시간 단위 예측이므로 분은 00만 허용합니다.",
        json_schema_extra={"example": "19:00"},
    )
    force_refresh: bool = Field(
        default=False,
        description="최신 외부 데이터를 다시 조회할지 여부입니다.",
    )
    visit_plan: VisitPlanSelection | None = None

    @field_validator("festival_id")
    @classmethod
    def validate_festival_id(cls, value: str) -> str:
        if value not in SUPPORTED_FESTIVALS:
            supported_ids = ", ".join(SUPPORTED_FESTIVALS)
            raise ValueError(
                f"지원하지 않는 festival_id입니다: {value}. 지원 ID: {supported_ids}"
            )
        return value

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        return parse_festival_date(value, "date").strftime("%Y-%m-%d")

    @field_validator("time")
    @classmethod
    def validate_time(cls, value: str) -> str:
        parts = value.strip().split(":")
        if (
            len(parts) != 2
            or not parts[0].isdigit()
            or not parts[1].isdigit()
        ):
            raise ValueError("time은 HH:00 형식이어야 합니다.")
        hour, minute = int(parts[0]), int(parts[1])
        if not 0 <= hour <= 23 or minute != 0:
            raise ValueError("time은 00:00~23:00 범위의 정각이어야 합니다.")
        return f"{hour:02d}:00"


class DatePredictionRequest(BaseModel):
    festival_name: str = Field(json_schema_extra={"example": "부산바다축제"})
    date: str = Field(json_schema_extra={"example": "2026-08-07"})
    force_refresh: bool = Field(
        default=False,
        description="최신 외부 데이터를 다시 조회할지 여부입니다.",
    )
    visit_plan: VisitPlanSelection | None = None

    @field_validator("festival_name")
    @classmethod
    def validate_festival_name(cls, value: str) -> str:
        normalized = value.strip()
        if normalized not in SUPPORTED_FESTIVALS.values():
            supported_names = ", ".join(SUPPORTED_FESTIVALS.values())
            raise ValueError(
                f"지원하지 않는 축제 이름입니다: {normalized}. "
                f"지원 축제: {supported_names}"
            )
        return normalized

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        return parse_festival_date(value, "date").strftime("%Y-%m-%d")


ROUTE_CATEGORY_SETTINGS = {
    "parking": {
        "label": "주차장",
        "aliases": ("주차", "주차장", "parking", "pk6"),
    },
    "public_transport": {
        "label": "대중교통",
        "aliases": (
            "교통",
            "대중교통",
            "지하철",
            "도시철도",
            "버스",
            "subway",
            "station",
            "transport",
            "sw8",
        ),
    },
    "restaurant": {
        "label": "음식점",
        "aliases": ("음식", "음식점", "restaurant", "fd6"),
    },
    "cafe": {
        "label": "카페",
        "aliases": ("카페", "cafe", "ce7"),
    },
}


def _matches_route_category(category: object, aliases: tuple[str, ...]) -> bool:
    normalized = str(category or "").strip().lower()
    return any(alias in normalized for alias in aliases)


def _route_place_payload(place: dict) -> dict:
    allowed_fields = (
        "place_name",
        "category",
        "distance_m",
        "score",
        "level",
        "longitude",
        "latitude",
        "distance_source",
        "distance_verified",
        "place_url",
        "place_source",
        "transport_type",
        "stop_id",
        "ars_no",
        "stop_type",
        "route_numbers",
        "measurement_type",
        "source",
        "confidence",
        "observed_at",
        "freshness_seconds",
        "occupied_spaces",
        "available_spaces",
        "capacity",
        "recommendation_eligible",
        "recommendation_eligibility_source",
        "recommendation_eligibility_basis",
        "festival_visitor_access_verified",
        "visitor_access_verification_source_url",
        "canonical_parking_name",
    )
    return {
        field: place[field]
        for field in allowed_fields
        if field in place
    }


def _route_score(place: dict) -> float | None:
    try:
        score = float(place.get("score"))
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _is_recommendation_eligible_parking(place: dict) -> bool:
    value = place.get("recommendation_eligible")
    eligible = value is True or str(value).strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not eligible:
        return False
    if str(place.get("measurement_type") or "").strip().lower() != "observed":
        return True
    available_spaces = place.get("available_spaces")
    if available_spaces is None:
        return True
    try:
        return math.isfinite(float(available_spaces)) and float(
            available_spaces
        ) > 0
    except (TypeError, ValueError):
        return False


def _route_point_for_place(place: dict, purpose: str):
    try:
        return route_point_from_mapping(
            place,
            default_name=str(place.get("place_name") or "주변 장소"),
            purpose=purpose,
        )
    except ValueError:
        # The prediction response remains useful even when an imported offline
        # place has an invalid optional coordinate.  Such a leg is explicitly
        # marked unavailable below instead of fabricating a distance.
        return None


def _provided_route_distance(place: dict) -> float:
    try:
        distance = float(place.get("distance_m", MAX_NEARBY_DISTANCE_M))
    except (TypeError, ValueError):
        return float(MAX_NEARBY_DISTANCE_M)
    if not math.isfinite(distance) or distance < 0:
        return float(MAX_NEARBY_DISTANCE_M)
    return distance


def _route_tiebreak_distance(
    place: dict,
    *,
    purpose: str,
    reference_point,
) -> tuple[int, float]:
    point = _route_point_for_place(place, purpose)
    if point is not None:
        distance = (
            haversine_distance_m(reference_point, point)
            if reference_point is not None
            else _provided_route_distance(place)
        )
        return (0, distance)
    # For equal congestion, keep a route-computable candidate ahead of a
    # legacy coordinate-less row even if the latter advertises a shorter
    # festival-relative distance.
    return (1, _provided_route_distance(place))


def _unavailable_route_segment(
    origin: dict,
    destination: dict,
    *,
    travel_mode: str,
) -> dict:
    return {
        "status": "unavailable",
        "from": origin,
        "to": destination,
        "distance_m": None,
        "duration_seconds": None,
        "duration_minutes": None,
        "travel_mode": travel_mode,
        "provider": None,
        "route_source": "coordinates_unavailable",
        "estimated": True,
        "fallback_used": False,
    }


def _build_recommended_route(
    selection: VisitPlanSelection,
    candidates: list[dict],
    *,
    date: str,
    time: str,
    festival_location: dict | None = None,
    festival_name: str = "축제장",
    route_provider: RoutingProvider | None = None,
) -> dict:
    travel_mode = selection.travel_mode or "walking"
    purposes = []
    if selection.arrival_mode:
        purposes.append(selection.arrival_mode)
    purposes.extend(selection.stops)

    steps = []
    route_nodes: list[dict] = []
    festival_point = (
        route_point_from_mapping(
            festival_location,
            default_name=festival_name,
            purpose="festival",
        )
        if festival_location
        else None
    )
    previous_point = None
    for purpose in purposes:
        settings = ROUTE_CATEGORY_SETTINGS[purpose]
        matched = [
            item
            for item in candidates
            if _matches_route_category(
                item.get("category"),
                settings["aliases"],
            )
            and _route_score(item) is not None
            and (
                purpose != "parking"
                or _is_recommendation_eligible_parking(item)
            )
        ]
        reference_point = previous_point or festival_point
        matched.sort(
            key=lambda item: (
                _route_score(item),
                _route_tiebreak_distance(
                    item,
                    purpose=purpose,
                    reference_point=reference_point,
                ),
            )
        )
        selected = matched[0] if matched else None
        place_payload = (
            _route_place_payload(selected) if selected is not None else None
        )
        step = {
            "purpose": purpose,
            "label": settings["label"],
            "status": "available" if selected is not None else "unavailable",
            "place": place_payload,
        }
        steps.append(step)
        if selected is None or place_payload is None:
            continue
        point = _route_point_for_place(selected, purpose)
        endpoint = {
            "name": str(selected.get("place_name") or settings["label"]),
            "purpose": purpose,
        }
        if point is not None:
            endpoint = point.as_dict()
            previous_point = point
        route_nodes.append(
            {
                "step_index": len(steps) - 1,
                "point": point,
                "endpoint": endpoint,
            }
        )

    if festival_location is not None:
        festival_endpoint = {
            "name": festival_name,
            "purpose": "festival",
        }
        if festival_point is not None:
            festival_endpoint = festival_point.as_dict()
        route_nodes.append(
            {
                "step_index": None,
                "point": festival_point,
                "endpoint": festival_endpoint,
            }
        )

    segments = []
    for origin_node, destination_node in zip(
        route_nodes,
        route_nodes[1:],
    ):
        origin_point = origin_node["point"]
        destination_point = destination_node["point"]
        if origin_point is None or destination_point is None:
            segment = _unavailable_route_segment(
                origin_node["endpoint"],
                destination_node["endpoint"],
                travel_mode=travel_mode,
            )
        else:
            segment = estimate_route_segment(
                origin_point,
                destination_point,
                travel_mode=travel_mode,
                provider=route_provider,
            )
            segment["status"] = "available"
        segments.append(segment)

        step_index = origin_node["step_index"]
        if step_index is not None:
            steps[step_index]["route_to_next"] = segment
            for field in (
                "from",
                "to",
                "distance_m",
                "duration_seconds",
                "duration_minutes",
                "travel_mode",
                "route_source",
                "estimated",
            ):
                steps[step_index][field] = segment[field]

    available_segments = [
        segment for segment in segments if segment["status"] == "available"
    ]
    complete = (
        bool(segments)
        and len(available_segments) == len(segments)
        and all(step["status"] == "available" for step in steps)
    )
    available_distance_subtotal = round(
        sum(float(segment["distance_m"]) for segment in available_segments),
        1,
    )
    available_duration_subtotal = sum(
        int(segment["duration_seconds"]) for segment in available_segments
    )

    return {
        "basis": {"date": date, "time": time},
        "operating_hours_used": False,
        "ranking": ["lower_congestion", "shorter_distance"],
        "ranking_detail": (
            "혼잡 점수를 우선하고, 점수가 같을 때 유효한 좌표가 있는 "
            "장소를 우선한 뒤 직전 선택 장소와의 좌표 기반 실제 "
            "구간거리가 짧은 장소를 선택합니다."
        ),
        "distance_basis": "actual_segment_coordinates",
        "route_status": (
            "complete"
            if complete
            else "partial"
            if available_segments
            else "unavailable"
        ),
        "routing_provider": (
            str(getattr(route_provider, "name", "")).strip()
            if route_provider is not None
            else configured_provider_name()
        ),
        "routing_providers_used": sorted(
            {
                str(segment["provider"])
                for segment in available_segments
                if segment.get("provider")
            }
        ),
        "fallback_used": any(
            bool(segment.get("fallback_used")) for segment in segments
        ),
        "travel_mode": travel_mode,
        "segments": segments,
        "segment_count": len(segments),
        "available_segment_count": len(available_segments),
        "available_distance_subtotal_m": (
            available_distance_subtotal if available_segments else None
        ),
        "available_duration_subtotal_seconds": (
            available_duration_subtotal if available_segments else None
        ),
        "available_duration_subtotal_minutes": (
            round(available_duration_subtotal / 60, 1)
            if available_segments
            else None
        ),
        # A partial route's known legs are exposed only as an explicit
        # subtotal.  Keeping total_* null prevents clients from presenting an
        # understated value as the complete itinerary distance or duration.
        "total_distance_m": (
            available_distance_subtotal if complete else None
        ),
        "total_duration_seconds": (
            available_duration_subtotal if complete else None
        ),
        "total_duration_minutes": (
            round(available_duration_subtotal / 60, 1)
            if complete
            else None
        ),
        "steps": steps,
    }


@app.get("/")
def root() -> dict:
    return {"message": "Festival Congestion AI 서버가 실행 중입니다."}


@app.get("/visit-plan/options")
def visit_plan_options() -> dict:
    return {
        "operating_hours_used": False,
        "recommendation_criteria": ["congestion", "distance"],
        "groups": [
            {
                "id": "arrival_mode",
                "label": "이동 방법",
                "selection_type": "single",
                "required": False,
                "options": [
                    {"value": "parking", "label": "주차장"},
                    {"value": "public_transport", "label": "대중교통"},
                ],
            },
            {
                "id": "stops",
                "label": "방문 장소",
                "selection_type": "multiple",
                "required": False,
                "options": [
                    {"value": "restaurant", "label": "음식점"},
                    {"value": "cafe", "label": "카페"},
                ],
            },
            {
                "id": "travel_mode",
                "label": "장소 사이 이동수단",
                "selection_type": "single",
                "required": False,
                "default": "walking",
                "options": [
                    {"value": "walking", "label": "도보"},
                    {"value": "bicycle", "label": "자전거"},
                    {
                        "value": "public_transport",
                        "label": "대중교통",
                    },
                    {"value": "driving", "label": "자동차"},
                ],
            },
        ],
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    festival = request.model_dump(exclude={"nearby_places"}, exclude_none=True)
    festival = normalize_festival_period(festival)

    places_df = pd.DataFrame([p.model_dump() for p in request.nearby_places])
    if places_df.empty:
        places_df = pd.DataFrame(
            columns=["place_name", "place_category", "category", "distance_m"]
        )
    else:
        places_df = places_df.rename(columns={"category": "place_category"})
        places_df["category"] = places_df["place_category"]

    return predict_festival_and_nearby(festival, places_df)


@app.post("/predict/auto")
def predict_auto(request: AutoPredictionRequest) -> dict:
    festival, nearby_places, metadata = build_live_prediction_input(
        request.festival_id,
        force_refresh=request.force_refresh,
    )
    result = predict_festival_and_nearby(
        festival,
        nearby_places,
        max_nearby_places=None,
    )
    result["data_metadata"] = metadata
    return result


@app.post("/predict/time")
def predict_at_time(request: TimePredictionRequest) -> dict:
    festival, nearby_places, metadata = build_live_prediction_input(
        request.festival_id,
        force_refresh=request.force_refresh,
    )
    festival = normalize_festival_period(festival)

    requested_date = parse_festival_date(request.date, "date")
    period_start = parse_festival_date(festival["start_date"], "start_date")
    period_end = parse_festival_date(festival["end_date"], "end_date")
    if not period_start.date() <= requested_date.date() <= period_end.date():
        raise HTTPException(
            status_code=400,
            detail=(
                f"요청 날짜가 축제 기간을 벗어났습니다: "
                f"{festival['start_date']} ~ {festival['end_date']}"
            ),
        )

    requested_hour = int(request.time[:2])
    start_hour = int(festival.get("start_hour", 8))
    end_hour = int(festival.get("end_hour", 24))
    if not start_hour <= requested_hour < end_hour:
        raise HTTPException(
            status_code=400,
            detail=(
                f"요청 시간이 예측 가능 시간대를 벗어났습니다: "
                f"{start_hour:02d}:00 ~ {end_hour:02d}:00"
            ),
        )

    prediction = predict_festival_and_nearby(
        festival,
        nearby_places,
        include_route_candidates=request.visit_plan is not None,
        include_all_nearby=True,
        target_date=request.date,
        target_hour=requested_hour,
        max_nearby_places=None,
    )
    requested_slot = next(
        (
            slot
            for slot in prediction["predictions"]
            if slot["date"] == request.date
            and slot["time"].startswith(request.time)
        ),
        None,
    )
    if requested_slot is None:
        raise HTTPException(
            status_code=400,
            detail="요청한 날짜와 시간대의 예측 결과를 생성할 수 없습니다.",
        )

    result = {
        "festival_id": request.festival_id,
        "festival_name": prediction["festival_name"],
        "date": request.date,
        "time": request.time,
        "time_range": requested_slot["time"],
        "festival_congestion": requested_slot["festival_congestion"],
        "nearby_1km_summary": requested_slot["nearby_1km_summary"],
        "nearby_1km_congestion": requested_slot["nearby_1km_congestion"],
        "nearby_1km_category_congestion": (
            requested_slot["nearby_1km_category_congestion"]
        ),
        "data_metadata": metadata,
    }
    if request.visit_plan is not None:
        result["selected_visit_plan"] = request.visit_plan.model_dump(
            exclude_none=True
        )
        result["recommended_route"] = _build_recommended_route(
            request.visit_plan,
            requested_slot.get("_route_candidates", []),
            date=request.date,
            time=request.time,
            festival_location=prediction["festival_location"],
            festival_name=prediction["festival_name"],
        )
    return result


@app.post("/predict/date")
def predict_at_date(request: DatePredictionRequest) -> dict:
    festival_id = next(
        festival_id
        for festival_id, festival_name in SUPPORTED_FESTIVALS.items()
        if festival_name == request.festival_name
    )
    festival, nearby_places, metadata = build_live_prediction_input(
        festival_id,
        force_refresh=request.force_refresh,
    )
    festival = normalize_festival_period(festival)

    requested_date = parse_festival_date(request.date, "date")
    period_start = parse_festival_date(festival["start_date"], "start_date")
    period_end = parse_festival_date(festival["end_date"], "end_date")
    if not period_start.date() <= requested_date.date() <= period_end.date():
        raise HTTPException(
            status_code=400,
            detail=(
                f"요청 날짜가 축제 기간을 벗어났습니다: "
                f"{festival['start_date']} ~ {festival['end_date']}"
            ),
        )

    prediction = predict_festival_and_nearby(
        festival,
        nearby_places,
        include_route_candidates=request.visit_plan is not None,
        target_date=request.date,
        max_nearby_places=None,
    )
    recommendation = next(
        (
            item
            for item in prediction["arrival_recommendations"]
            if item["date"] == request.date
        ),
        None,
    )
    hourly_slots = [
        slot
        for slot in prediction["predictions"]
        if slot["date"] == request.date
    ]
    if recommendation is None or not hourly_slots:
        raise HTTPException(
            status_code=400,
            detail="요청한 날짜의 추천 시간과 혼잡도를 생성할 수 없습니다.",
        )

    hourly_congestion = [
        {
            "time": slot["time"],
            "festival_congestion": slot["festival_congestion"],
        }
        for slot in hourly_slots
    ]

    result = {
        "festival_id": festival_id,
        "festival_name": prediction["festival_name"],
        "date": request.date,
        "recommended_arrival": {
            "time": recommendation["recommended_arrival_time"],
            "time_range": recommendation["recommended_arrival_window"],
            "main_event_time": recommendation["main_event_time"],
            "expected_congestion": recommendation["expected_congestion"],
            "reason": recommendation["reason"],
        },
        "hourly_congestion": hourly_congestion,
        "data_metadata": metadata,
    }
    if request.visit_plan is not None:
        recommended_slot = next(
            (
                slot
                for slot in hourly_slots
                if slot["time"].startswith(
                    recommendation["recommended_arrival_time"]
                )
            ),
            None,
        )
        result["selected_visit_plan"] = request.visit_plan.model_dump(
            exclude_none=True
        )
        result["recommended_route"] = _build_recommended_route(
            request.visit_plan,
            (
                recommended_slot.get("_route_candidates", [])
                if recommended_slot
                else []
            ),
            date=request.date,
            time=recommendation["recommended_arrival_time"],
            festival_location=prediction["festival_location"],
            festival_name=prediction["festival_name"],
        )
    return result
