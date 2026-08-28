import pytest
from pydantic import ValidationError

from src.api import PredictionRequest


BASE_REQUEST = {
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
    "nearby_places": [
        {"place_name": "다대포해수욕장역 주변", "category": "교통", "distance_m": 300}
    ],
}


@pytest.mark.parametrize(
    "field,value",
    [
        ("eventstartdate", "2025-99-99"),
        ("rain_mm", -1),
        ("start_hour", 24),
    ],
)
def test_prediction_request_rejects_invalid_values(field, value):
    payload = dict(BASE_REQUEST)
    payload[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


def test_prediction_request_rejects_reversed_hours():
    payload = dict(BASE_REQUEST)
    payload["start_hour"] = 20
    payload["end_hour"] = 19

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


def test_prediction_request_accepts_hourly_weather():
    payload = dict(BASE_REQUEST)
    payload["weather_by_hour"] = [
        {"date": "2025-08-01", "hour": 19, "temperature": 27.5, "rain_mm": 0}
    ]

    request = PredictionRequest(**payload)

    assert request.weather_by_hour[0].hour == 19


@pytest.mark.parametrize(
    "festival_id,festival_name",
    [
        ("unsupported_festival", "지원하지 않는 축제"),
        ("busan_sea_festival", "부산국제영화제"),
    ],
)
def test_prediction_request_rejects_unsupported_or_mismatched_festival(
    festival_id,
    festival_name,
):
    payload = dict(BASE_REQUEST)
    payload["festival_id"] = festival_id
    payload["festival_name"] = festival_name

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


def test_prediction_request_rejects_place_outside_one_kilometer():
    payload = dict(BASE_REQUEST)
    payload["nearby_places"] = [
        {"place_name": "범위 밖 장소", "category": "기타", "distance_m": 1000.1}
    ]

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


@pytest.mark.parametrize(
    "coordinate",
    [
        {"map_x": 128.9681},
        {"map_y": 35.0465},
    ],
)
def test_prediction_request_requires_nearby_coordinate_pair(coordinate):
    payload = dict(BASE_REQUEST)
    payload["nearby_places"] = [
        {
            "place_name": "좌표가 불완전한 장소",
            "category": "교통",
            "distance_m": 10,
            **coordinate,
        }
    ]

    with pytest.raises(ValidationError, match="함께 입력"):
        PredictionRequest(**payload)


def test_prediction_request_rejects_period_longer_than_limit():
    payload = dict(BASE_REQUEST)
    payload["eventenddate"] = "20250815"

    with pytest.raises(ValidationError, match="최대 14일"):
        PredictionRequest(**payload)


def test_prediction_request_rejects_too_many_nearby_places():
    payload = dict(BASE_REQUEST)
    payload["nearby_places"] = [
        {"place_name": f"장소 {index}", "category": "기타", "distance_m": index}
        for index in range(1001)
    ]

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)


def test_prediction_request_rejects_weather_outside_event_hours():
    payload = dict(BASE_REQUEST)
    payload["weather_by_hour"] = [
        {"date": "2025-08-01", "hour": 7, "temperature": 27, "rain_mm": 0}
    ]

    with pytest.raises(ValidationError, match="운영 시간"):
        PredictionRequest(**payload)


@pytest.mark.parametrize(
    "patch,error_message",
    [
        ({"start_date": "2025-08-02"}, "시작일"),
        ({"end_date": "2025-08-04"}, "종료일"),
        ({"days": 2}, "days"),
    ],
)
def test_prediction_request_rejects_conflicting_period_inputs(
    patch,
    error_message,
):
    payload = dict(BASE_REQUEST)
    payload.update(patch)

    with pytest.raises(ValidationError, match=error_message):
        PredictionRequest(**payload)


def test_prediction_request_accepts_matching_period_inputs():
    payload = dict(BASE_REQUEST)
    payload.update(
        {
            "start_date": "2025-08-01",
            "end_date": "2025-08-03",
            "days": 3,
        }
    )

    request = PredictionRequest(**payload)

    assert request.days == 3


def test_prediction_request_rejects_main_event_outside_operating_hours():
    payload = dict(BASE_REQUEST)
    payload["end_hour"] = 19
    payload["main_event_hour"] = 19

    with pytest.raises(ValidationError, match="main_event_hour"):
        PredictionRequest(**payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("map_x", -180.1),
        ("map_x", 180.1),
        ("map_y", -90.1),
        ("map_y", 90.1),
    ],
)
def test_prediction_request_rejects_invalid_coordinates(field, value):
    payload = dict(BASE_REQUEST)
    payload[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**payload)
