"""FastAPI 예측 서버"""

from __future__ import annotations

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
    return result

# ------------------------------------------------------------
# 커뮤니티
# ------------------------------------------------------------

import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .location_normalizer import normalize_location
except ImportError:
    from location_normalizer import normalize_location


# ------------------------------------------------------------
# Community NLP Model Configuration
# ------------------------------------------------------------

COMMUNITY_LABELS = [
    "여유",
    "보통",
    "혼잡",
    "매우혼잡",
]

# 환경변수가 있으면 환경변수를 우선 사용
# 없으면 프로젝트의 models/congestion-klue-bert-edge-v2 사용
_DEFAULT_COMMUNITY_MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "congestion-klue-bert-edge-v2"
)

COMMUNITY_MODEL_DIR = os.getenv(
    "COMMUNITY_MODEL_DIR",
    str(_DEFAULT_COMMUNITY_MODEL_DIR),
)

community_tokenizer = None
community_model = None

community_device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# Request / Response Models
# ------------------------------------------------------------

class CommunityPredictRequest(BaseModel):
    text: str = Field(
        min_length=2,
        max_length=500,
        json_schema_extra={
            "example": "사람이 너무 많아서 앞으로 움직이기 힘들어요"
        },
    )


class CommunityPredictResponse(BaseModel):
    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]


class LocationNormalizeRequest(BaseModel):
    location: str = Field(
        min_length=1,
        max_length=100,
        json_schema_extra={
            "example": "메인 스테이지"
        },
    )


class LocationNormalizeResponse(BaseModel):
    original_location: str
    normalized_location: str
    confidence: float
    match_method: str


class CommunityAnalyzeRequest(BaseModel):
    text: str = Field(
        min_length=2,
        max_length=500,
        json_schema_extra={
            "example": "사람이 너무 많아서 움직이기 힘들어요"
        },
    )


class CommunityAnalyzeResponse(BaseModel):
    keywords: list[str]
    congestion: CommunityPredictResponse


# ------------------------------------------------------------
# Model Loader
# ------------------------------------------------------------

def load_community_model():
    """
    커뮤니티 혼잡도 KLUE-BERT 모델을 최초 요청 시 한 번만 로딩한다.

    모델이 이미 로딩되어 있으면 다시 로딩하지 않는다.
    """

    global community_tokenizer
    global community_model

    if (
        community_tokenizer is not None
        and community_model is not None
    ):
        return

    model_path = Path(COMMUNITY_MODEL_DIR)

    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "커뮤니티 혼잡도 모델을 찾을 수 없습니다. "
                f"모델 경로: {COMMUNITY_MODEL_DIR}"
            ),
        )

    try:
        community_tokenizer = AutoTokenizer.from_pretrained(
            str(model_path)
        )

        community_model = (
            AutoModelForSequenceClassification.from_pretrained(
                str(model_path)
            )
        )

        community_model.to(community_device)
        community_model.eval()

    except Exception as exc:
        community_tokenizer = None
        community_model = None

        raise HTTPException(
            status_code=503,
            detail=f"커뮤니티 혼잡도 모델 로딩 실패: {exc}",
        ) from exc


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

def run_community_prediction(
    text: str,
) -> CommunityPredictResponse:

    load_community_model()

    encoded = community_tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    encoded = {
        key: value.to(community_device)
        for key, value in encoded.items()
    }

    with torch.inference_mode():

        logits = community_model(
            **encoded
        ).logits[0]

        probabilities = torch.softmax(
            logits,
            dim=-1,
        ).cpu().tolist()

    label_id = int(
        max(
            range(len(probabilities)),
            key=lambda index: probabilities[index],
        )
    )

    return CommunityPredictResponse(
        label=COMMUNITY_LABELS[label_id],

        label_id=label_id,

        confidence=round(
            float(probabilities[label_id]),
            6,
        ),

        probabilities={
            COMMUNITY_LABELS[index]: round(
                float(probability),
                6,
            )
            for index, probability
            in enumerate(probabilities)
        },
    )


COMMUNITY_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("사람 많음", ("사람이 너무 많", "사람이 많", "사람 많", "인파", "붐비", "북적", "몰려")),
    ("이동 어려움", ("움직이기 힘", "움직일 수 없", "못 움직", "이동하기 어렵", "이동이 어렵", "지나가기 힘", "통행이 어렵")),
    ("긴 대기줄", ("줄이 길", "긴 줄", "대기줄", "줄 서", "웨이팅", "대기가 길")),
    ("입장 지연", ("입장 지연", "입장이 늦", "입장 못", "입장이 막")),
    ("교통 혼잡", ("차가 막", "교통 체증", "교통 혼잡", "정체", "주차가 어렵", "주차 자리")),
    ("안전 위험", ("위험", "압사", "넘어질", "밀치", "부딪")),
    ("혼잡", ("혼잡", "복잡")),
    ("한산함", ("한산", "널널", "여유", "사람이 없", "사람 없")),
)


def extract_community_keywords(text: str, max_keywords: int = 5) -> list[str]:
    """제보 문장에서 혼잡 상황을 설명하는 표준 키워드를 추출한다."""

    normalized_text = " ".join(text.strip().lower().split())
    matches: list[tuple[int, int, str]] = []

    for rule_order, (keyword, expressions) in enumerate(COMMUNITY_KEYWORD_RULES):
        positions = [
            normalized_text.find(expression)
            for expression in expressions
            if expression in normalized_text
        ]
        if positions:
            matches.append((min(positions), rule_order, keyword))

    matches.sort()
    return [keyword for _, _, keyword in matches[:max_keywords]]


# ------------------------------------------------------------
# API 1
# 커뮤니티 문장 혼잡도 분류
# ------------------------------------------------------------

@app.post(
    "/api/v1/congestion/predict",
    response_model=CommunityPredictResponse,
    tags=["Community AI"],
)
def predict_community_congestion(
    request: CommunityPredictRequest,
):

    return run_community_prediction(
        request.text
    )


# ------------------------------------------------------------
# API 2
# 장소명 표준화
#
# 예:
# 메인 스테이지
# Main Stage
# 본무대
#
#        ↓
#
# 메인무대 앞
# ------------------------------------------------------------

@app.post(
    "/api/v1/locations/normalize",
    response_model=LocationNormalizeResponse,
    tags=["Community AI"],
)
def normalize_community_location(
    request: LocationNormalizeRequest,
):

    canonical, confidence, method = normalize_location(
        request.location
    )

    return LocationNormalizeResponse(
        original_location=request.location,
        normalized_location=canonical,
        confidence=confidence,
        match_method=method,
    )


# ------------------------------------------------------------
# API 3
# 커뮤니티 제보 통합 분석
#
# 키워드 추출
# +
# 혼잡도 NLP 분석
# ------------------------------------------------------------

@app.post(
    "/api/v1/community/analyze",
    response_model=CommunityAnalyzeResponse,
    tags=["Community AI"],
)
def analyze_community_report(
    request: CommunityAnalyzeRequest,
):
    congestion_result = run_community_prediction(
        request.text
    )

    return CommunityAnalyzeResponse(
        keywords=extract_community_keywords(request.text),
        congestion=congestion_result,
    )
