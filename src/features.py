"""혼잡도 예측용 특징 생성 코드"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd


ISO_DATE_FORMAT = "%Y-%m-%d"
TOURAPI_DATE_FORMAT = "%Y%m%d"


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _first_value(*values: Any) -> Any:
    for value in values:
        if _has_value(value):
            return value
    return None


def parse_festival_date(value: Any, field_name: str = "date") -> datetime:
    """YYYYMMDD(TourAPI) 또는 YYYY-MM-DD 형식의 날짜를 파싱합니다."""
    if not _has_value(value):
        raise ValueError(f"{field_name} 값이 비어 있습니다.")

    text = str(value).strip()
    for date_format in (TOURAPI_DATE_FORMAT, ISO_DATE_FORMAT):
        try:
            return datetime.strptime(text, date_format)
        except ValueError:
            continue

    raise ValueError(
        f"{field_name}는 YYYYMMDD 또는 YYYY-MM-DD 형식이어야 합니다: {value}"
    )


def format_tourapi_date(value: Any, field_name: str = "date") -> str:
    """날짜 값을 한국관광공사 TourAPI 요청 형식(YYYYMMDD)으로 변환합니다."""
    return parse_festival_date(value, field_name).strftime(TOURAPI_DATE_FORMAT)


def normalize_festival_period(festival: dict) -> dict:
    """TourAPI 날짜 필드를 내부 예측 형식으로 정규화합니다.

    TourAPI 응답은 eventstartdate/eventenddate를 YYYYMMDD로 내려줍니다.
    예측 로직은 start_date(YYYY-MM-DD)와 days를 사용하므로 여기서 변환합니다.
    """
    result = dict(festival)
    start_values = [
        (field_name, result.get(field_name))
        for field_name in ("start_date", "eventstartdate", "eventStartDate")
        if _has_value(result.get(field_name))
    ]
    parsed_starts = [
        (field_name, parse_festival_date(value, field_name))
        for field_name, value in start_values
    ]
    if len({parsed.date() for _, parsed in parsed_starts}) > 1:
        raise ValueError("시작일 입력값들이 서로 일치하지 않습니다.")

    end_values = [
        (field_name, result.get(field_name))
        for field_name in ("end_date", "eventenddate", "eventEndDate")
        if _has_value(result.get(field_name))
    ]
    parsed_ends = [
        (field_name, parse_festival_date(value, field_name))
        for field_name, value in end_values
    ]
    if len({parsed.date() for _, parsed in parsed_ends}) > 1:
        raise ValueError("종료일 입력값들이 서로 일치하지 않습니다.")

    raw_start = _first_value(
        result.get("start_date"),
        result.get("eventstartdate"),
        result.get("eventStartDate"),
    )
    raw_end = _first_value(
        result.get("end_date"),
        result.get("eventenddate"),
        result.get("eventEndDate"),
    )

    start = parse_festival_date(raw_start, "start_date/eventstartdate")
    result["start_date"] = start.strftime(ISO_DATE_FORMAT)

    if _has_value(raw_end):
        end = parse_festival_date(raw_end, "end_date/eventenddate")
        if end < start:
            raise ValueError("eventenddate는 eventstartdate보다 빠를 수 없습니다.")
        result["end_date"] = end.strftime(ISO_DATE_FORMAT)
        result["days"] = (end - start).days + 1
        raw_days = festival.get("days")
        if _has_value(raw_days) and int(raw_days) != result["days"]:
            raise ValueError(
                "days가 시작일과 종료일로 계산한 축제 기간과 일치하지 않습니다."
            )
    else:
        raw_days = result.get("days")
        if not _has_value(raw_days):
            raise ValueError("end_date/eventenddate 또는 days 중 하나는 필요합니다.")
        days = int(raw_days)
        if days < 1:
            raise ValueError("days는 1 이상이어야 합니다.")
        result["days"] = days
        result["end_date"] = (start + timedelta(days=days - 1)).strftime(
            ISO_DATE_FORMAT
        )

    return result


def generate_hourly_slots(
    start_date: str,
    days: int,
    start_hour: int = 8,
    end_hour: int = 24,
) -> pd.DataFrame:
    """축제 기간의 시간대 슬롯을 생성합니다.

    예: 10일, 08~24시라면 16시간 × 10일 = 160개 행 생성.
    end_hour=24는 23:00~24:00 슬롯까지 생성한다는 뜻입니다.
    """
    start = parse_festival_date(start_date, "start_date")
    rows = []

    for day_index in range(days):
        current_date = start + timedelta(days=day_index)
        for hour in range(start_hour, end_hour):
            rows.append(
                {
                    "date": current_date.strftime("%Y-%m-%d"),
                    "festival_day": day_index + 1,
                    "hour": hour,
                    "hours_since_start": day_index * 24 + (hour - start_hour),
                    "time_label": f"{hour:02d}:00~{hour + 1:02d}:00",
                    "day_of_week": current_date.weekday(),  # 월=0, 일=6
                    "is_weekend": int(current_date.weekday() >= 5),
                }
            )
    return pd.DataFrame(rows)


def parse_timestamp(value: Any) -> datetime:
    """다양한 타임스탬프 형식을 파싱합니다. ISO 형식 또는 `YYYY-MM-DD HH:MM:SS` 를 시도합니다."""
    if not _has_value(value):
        raise ValueError("타임스탬프 값이 비어 있습니다.")

    text = str(value).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"지원하지 않는 타임스탬프 형식입니다: {value}")


def map_past_events_to_festival(
    festival: dict,
    past_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    past_start_date_col: str | None = None,
) -> pd.DataFrame:
    """과거 방문/이벤트 레코드의 타임스탬프를 현재 축제의 슬롯 기준으로 정렬합니다.

    동작:
    - past_df에서 각 행의 타임스탬프를 파싱
    - (선택) 과거 축제의 시작일(past_start_date_col)이 있으면 이를 기준으로 festival_day를 계산
    - 현재 `festival`의 `start_date`와 `start_hour` 기준으로 `festival_day`, `hour`, `hours_since_start`를 생성
    - 기본 시간 특징(점심/저녁/메인 이벤트 등)을 추가하여 예측 입력으로 변환
    """
    festival = normalize_festival_period(festival)
    start = parse_festival_date(festival["start_date"], "start_date")
    start_hour = int(festival.get("start_hour", 8))

    df = past_df.copy()
    df["_ts"] = df[timestamp_col].apply(parse_timestamp)

    # 만약 과거 레코드마다 과거 축제의 시작일이 함께 있으면 그 시작일을 기준으로 day offset 계산
    if past_start_date_col and past_start_date_col in df.columns:
        df["_past_start"] = df[past_start_date_col].apply(parse_festival_date)
        df["day_offset"] = (df["_ts"].dt.date - df["_past_start"].dt.date).apply(lambda d: d.days)
    else:
        # 과거 데이터에 축제 기간이 포함되어 있고 첫 날짜를 전체 기준으로 사용할 때
        # 가장 빠른 날짜를 과거 시작일로 가정
        min_date = df["_ts"].dt.date.min()
        df["day_offset"] = (df["_ts"].dt.date - min_date).apply(lambda d: d.days)

    # 현재 축제 기준 값으로 매핑
    df["festival_day"] = df["day_offset"] + 1
    df["hour"] = df["_ts"].dt.hour
    df["hours_since_start"] = df["day_offset"] * 24 + (df["hour"] - start_hour)

    # 날짜 라벨(현재 축제 start_date에 offset 적용)
    df["date"] = df["festival_day"].apply(lambda d: (start + timedelta(days=int(d) - 1)).strftime("%Y-%m-%d"))
    df["time_label"] = df["hour"].apply(lambda h: f"{h:02d}:00~{h+1:02d}:00")
    df["day_of_week"] = df["date"].apply(lambda s: datetime.strptime(s, ISO_DATE_FORMAT).weekday())
    df["is_weekend"] = df["day_of_week"].apply(lambda w: int(w >= 5))

    # 시간 특징 추가
    df = add_time_features(df)

    # main event 플래그
    df["main_event_hour"] = int(festival.get("main_event_hour", 19))
    df["is_main_event_time"] = (df["hour"] == df["main_event_hour"]).astype(int)

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """시간대 기반 특징을 추가합니다."""
    result = df.copy()
    result["is_lunch_time"] = result["hour"].between(11, 13).astype(int)
    result["is_dinner_time"] = result["hour"].between(17, 20).astype(int)
    result["is_night_time"] = result["hour"].between(20, 23).astype(int)
    result["is_opening_time"] = result["hour"].between(8, 10).astype(int)
    result["is_closing_time"] = result["hour"].between(22, 23).astype(int)
    return result


def _filter_prediction_slots(
    slots: pd.DataFrame,
    *,
    target_date: str | None = None,
    target_hour: int | None = None,
) -> pd.DataFrame:
    """요청한 날짜·시간만 남겨 대량 장소 예측 행 생성을 줄입니다."""
    result = slots
    if target_date is not None:
        normalized_date = parse_festival_date(
            target_date,
            "target_date",
        ).strftime(ISO_DATE_FORMAT)
        result = result[result["date"] == normalized_date]
    if target_hour is not None:
        result = result[result["hour"] == int(target_hour)]
    return result.reset_index(drop=True)


def apply_weather_by_hour(rows: pd.DataFrame, festival: dict) -> pd.DataFrame:
    """Apply per-date/hour weather overrides when a forecast list is provided."""
    result = rows.copy()
    result["temperature"] = float(festival.get("temperature", 28))
    result["rain_mm"] = float(festival.get("rain_mm", 0))

    weather_items = festival.get("weather_by_hour") or festival.get("hourly_weather") or []
    if weather_items:
        normalized_weather = []
        for item in weather_items:
            weather_item = dict(item)
            if _has_value(weather_item.get("timestamp")):
                parsed = parse_timestamp(weather_item["timestamp"])
                weather_date = parsed.strftime(ISO_DATE_FORMAT)
                weather_hour = parsed.hour
            else:
                weather_date = parse_festival_date(
                    weather_item.get("date"),
                    "weather_by_hour.date",
                ).strftime(ISO_DATE_FORMAT)
                if not _has_value(weather_item.get("hour")):
                    raise ValueError(
                        "weather_by_hour 항목은 timestamp 또는 date+hour가 필요합니다."
                    )
                weather_hour = int(weather_item["hour"])

            if not 0 <= weather_hour <= 23:
                raise ValueError("weather_by_hour.hour는 0~23 범위여야 합니다.")

            normalized_weather.append(
                {
                    "date": weather_date,
                    "hour": weather_hour,
                    "temperature": float(weather_item["temperature"]),
                    "rain_mm": float(weather_item.get("rain_mm", 0)),
                }
            )

        weather = pd.DataFrame(normalized_weather)
        # Direct Python callers may bypass API validation. Keeping the last
        # value prevents a many-to-many merge from duplicating prediction rows.
        weather = weather.drop_duplicates(["date", "hour"], keep="last")
        weather = weather.rename(
            columns={
                "temperature": "_weather_temperature",
                "rain_mm": "_weather_rain_mm",
            }
        )
        result = result.merge(
            weather,
            on=["date", "hour"],
            how="left",
            validate="many_to_one",
        )
        result["temperature"] = result["_weather_temperature"].fillna(result["temperature"])
        result["rain_mm"] = result["_weather_rain_mm"].fillna(result["rain_mm"])
        result = result.drop(columns=["_weather_temperature", "_weather_rain_mm"])

    result["is_rain"] = (pd.to_numeric(result["rain_mm"], errors="coerce").fillna(0) > 0).astype(int)
    return result


def build_festival_prediction_rows(
    festival: dict,
    nearby_places: pd.DataFrame | None = None,
    *,
    target_date: str | None = None,
    target_hour: int | None = None,
) -> pd.DataFrame:
    """축제장 내부 혼잡도 예측용 입력 데이터를 생성합니다."""
    festival = normalize_festival_period(festival)
    slots = generate_hourly_slots(
        start_date=festival["start_date"],
        days=int(festival["days"]),
        start_hour=int(festival.get("start_hour", 8)),
        end_hour=int(festival.get("end_hour", 24)),
    )
    rows = _filter_prediction_slots(
        add_time_features(slots),
        target_date=target_date,
        target_hour=target_hour,
    )
    rows["festival_id"] = festival["festival_id"]
    rows["festival_name"] = festival["festival_name"]
    rows["map_x"] = float(festival["map_x"])
    rows["map_y"] = float(festival["map_y"])
    rows["expected_total_visitors"] = int(festival.get("expected_total_visitors", 50000))
    rows["main_event_hour"] = int(festival.get("main_event_hour", 19))
    rows["is_main_event_time"] = (rows["hour"] == rows["main_event_hour"]).astype(int)

    rows = apply_weather_by_hour(rows, festival)

    if nearby_places is not None and len(nearby_places) > 0:
        rows["nearby_place_count"] = len(nearby_places)
        rows["nearby_avg_distance_m"] = pd.to_numeric(
            nearby_places.get("distance_m", pd.Series([500])), errors="coerce"
        ).mean()
    else:
        rows["nearby_place_count"] = int(festival.get("nearby_place_count", 50))
        rows["nearby_avg_distance_m"] = float(festival.get("nearby_avg_distance_m", 500))

    return rows


def build_nearby_place_prediction_rows(
    festival: dict,
    nearby_places: pd.DataFrame,
    *,
    target_date: str | None = None,
    target_hour: int | None = None,
) -> pd.DataFrame:
    """반경 1km 주변 장소별 혼잡도 예측용 입력 데이터를 생성합니다."""
    festival = normalize_festival_period(festival)
    slots = generate_hourly_slots(
        start_date=festival["start_date"],
        days=int(festival["days"]),
        start_hour=int(festival.get("start_hour", 8)),
        end_hour=int(festival.get("end_hour", 24)),
    )
    slots = _filter_prediction_slots(
        add_time_features(slots),
        target_date=target_date,
        target_hour=target_hour,
    )

    if nearby_places.empty:
        return pd.DataFrame()

    # Keep the historical place-major ordering (all slots for place 1, then
    # all slots for place 2) while constructing the Cartesian product once.
    # This ordering is also the contract used by
    # ``_attach_nearby_passthrough_fields`` in ``predict.py``.
    places = nearby_places.reset_index(drop=True)
    place_rows = pd.DataFrame(index=places.index)
    place_rows["place_name"] = (
        places["place_name"]
        if "place_name" in places
        else "주변 장소"
    )
    place_rows["place_category"] = (
        places["category"].map(str)
        if "category" in places
        else "unknown"
    )
    distance_values = (
        places["distance_m"]
        if "distance_m" in places
        else pd.Series(500, index=places.index)
    )
    place_rows["distance_m"] = distance_values.map(
        lambda value: float(value) if _has_value(value) else 500.0
    )
    place_rows["map_x"] = (
        places["map_x"] if "map_x" in places else None
    )
    place_rows["map_y"] = (
        places["map_y"] if "map_y" in places else None
    )
    place_url_values = (
        places["place_url"]
        if "place_url" in places
        else pd.Series(None, index=places.index)
    )
    place_rows["place_url"] = place_url_values.map(
        lambda value: str(value).strip() if _has_value(value) else ""
    )
    for field in (
        "parking_id",
        "live_congestion_score",
        "live_congestion_level",
        "live_congestion_source",
        "live_observed_at",
        "live_is_fresh",
        "live_age_seconds",
        "live_confidence",
        "parking_occupied",
        "parking_available",
        "parking_capacity",
        "recommendation_eligible",
        "recommendation_eligibility_source",
        "recommendation_eligibility_basis",
    ):
        values = (
            places[field]
            if field in places
            else pd.Series(None, index=places.index)
        )
        place_rows[field] = values.map(
            lambda value: value if _has_value(value) else None
        )

    slot_columns = list(slots.columns)
    place_columns = list(place_rows.columns)
    rows = place_rows.merge(slots, how="cross", sort=False)
    rows = rows[slot_columns + place_columns]
    rows["festival_id"] = festival["festival_id"]
    rows["festival_name"] = festival["festival_name"]

    # Match the pre-vectorization column layout so downstream callers that
    # inspect DataFrame columns continue to see the same stable order.
    rows = rows[
        slot_columns
        + ["festival_id", "festival_name"]
        + place_columns
    ]
    rows["expected_total_visitors"] = int(
        festival.get("expected_total_visitors", 50000)
    )
    rows["main_event_hour"] = int(festival.get("main_event_hour", 19))
    rows["is_main_event_time"] = (
        rows["hour"] == rows["main_event_hour"]
    ).astype(int)

    # Weather normalization and merging used to run once per place. Applying
    # it to the complete batch is equivalent and avoids repeated parsing and
    # many-to-one merges for large offline place sets.
    rows = apply_weather_by_hour(rows, festival)
    rows["nearby_place_count"] = len(nearby_places)
    rows["nearby_avg_distance_m"] = pd.to_numeric(
        nearby_places.get("distance_m", pd.Series([500])), errors="coerce"
    ).mean()
    return rows.reset_index(drop=True)


def congestion_level(score: float) -> str:
    """혼잡도 점수를 등급으로 변환합니다."""
    if score <= 30:
        return "여유"
    if score <= 60:
        return "보통"
    if score <= 80:
        return "혼잡"
    return "매우 혼잡"
