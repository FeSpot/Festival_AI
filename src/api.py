"""FastAPI 예측 서버"""

from __future__ import annotations

import pandas as pd
from fastapi import FastAPI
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


@app.get("/")
def root() -> dict:
    return {"message": "Festival Congestion AI 서버가 실행 중입니다."}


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
    result = predict_festival_and_nearby(festival, nearby_places)
    result["data_metadata"] = metadata
    return result
