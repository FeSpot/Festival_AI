"""FastAPI 예측 서버"""

from __future__ import annotations

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

try:
    from .features import normalize_festival_period
    from .predict import predict_festival_and_nearby
except ImportError:
    from features import normalize_festival_period
    from predict import predict_festival_and_nearby


app = FastAPI(title="Festival Congestion AI", version="0.1.0")


class NearbyPlace(BaseModel):
    place_name: str = Field(example="다대포해수욕장역 주변")
    category: str = Field(example="교통")
    distance_m: float = Field(example=300)


class PredictionRequest(BaseModel):
    festival_id: str = Field(example="busan_sea_festival")
    festival_name: str = Field(example="부산바다축제")
    eventstartdate: str | None = Field(default=None, example="20250801")
    eventenddate: str | None = Field(default=None, example="20250803")
    start_date: str | None = Field(default=None, example="2025-08-01")
    end_date: str | None = Field(default=None, example="2025-08-03")
    days: int | None = Field(default=None, example=3)
    start_hour: int = Field(default=8, example=8)
    end_hour: int = Field(default=24, example=24)
    map_x: float = Field(example=128.9666)
    map_y: float = Field(example=35.0475)
    expected_total_visitors: int = Field(default=50000, example=80000)
    main_event_hour: int = Field(default=19, example=19)
    temperature: float = Field(default=28, example=29)
    rain_mm: float = Field(default=0, example=0)
    nearby_places: list[NearbyPlace]

    @model_validator(mode="after")
    def require_period(self) -> "PredictionRequest":
        if not self.start_date and not self.eventstartdate:
            raise ValueError("start_date 또는 eventstartdate 중 하나는 필요합니다.")
        if not self.eventenddate and not self.end_date and not self.days:
            raise ValueError("eventenddate, end_date, days 중 하나는 필요합니다.")
        return self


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
