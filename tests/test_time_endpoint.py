import pandas as pd
from fastapi.testclient import TestClient

from src import api
from src.api import app


FESTIVAL = {
    "festival_id": "busan_sea_festival",
    "festival_name": "부산바다축제",
    "start_date": "2026-08-07",
    "end_date": "2026-08-07",
    "start_hour": 18,
    "end_hour": 21,
    "map_x": 128.968,
    "map_y": 35.046,
    "expected_total_visitors": 80000,
    "main_event_hour": 19,
    "temperature": 29,
    "rain_mm": 0,
    "weather_by_hour": [],
}

NEARBY_PLACES = pd.DataFrame(
    [
        {
            "place_name": "테스트 식당",
            "category": "음식",
            "distance_m": 120.5,
            "map_x": 128.9684,
            "map_y": 35.0472,
        },
        {
            "place_name": "테스트 카페",
            "category": "카페",
            "distance_m": 220.0,
            "map_x": 128.9671,
            "map_y": 35.0480,
        },
        {
            "place_name": "테스트 주차장",
            "category": "주차",
            "distance_m": 320.0,
            "map_x": 128.9669,
            "map_y": 35.0485,
        },
    ]
)

METADATA = {
    "nearby_places": {
        "source": "kakao_local_search",
        "count": 3,
    }
}


def _mock_live_input(monkeypatch):
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (
            FESTIVAL.copy(),
            NEARBY_PLACES.copy(),
            METADATA.copy(),
        ),
    )


def test_predict_time_returns_festival_and_nearby_congestion(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-07",
            "time": "19:00",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["festival_name"] == "부산바다축제"
    assert result["date"] == "2026-08-07"
    assert result["time"] == "19:00"
    assert result["time_range"] == "19:00~20:00"
    assert 0 <= result["festival_congestion"]["score"] <= 100
    assert len(result["nearby_1km_congestion"]) == 3
    assert set(result["nearby_1km_category_congestion"]) == {
        "restaurants",
        "cafes",
        "parking_lots",
    }
    assert (
        result["nearby_1km_category_congestion"]["restaurants"]["place_count"]
        == 1
    )
    assert result["nearby_1km_category_congestion"]["cafes"]["place_count"] == 1
    assert (
        result["nearby_1km_category_congestion"]["parking_lots"]["place_count"]
        == 1
    )
    assert result["data_metadata"] == METADATA


def test_predict_time_returns_400_outside_festival_period(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-08",
            "time": "19:00",
        },
    )

    assert response.status_code == 400


def test_predict_time_returns_400_outside_operating_hours(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-07",
            "time": "17:00",
        },
    )

    assert response.status_code == 400


def test_predict_time_rejects_non_hourly_time(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-07",
            "time": "19:30",
        },
    )

    assert response.status_code == 422


def test_predict_date_returns_recommendation_and_hourly_congestion(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/date",
        json={
            "festival_name": "부산바다축제",
            "date": "2026-08-07",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["festival_id"] == "busan_sea_festival"
    assert result["festival_name"] == "부산바다축제"
    assert result["date"] == "2026-08-07"
    assert result["recommended_arrival"]["time"]
    assert result["recommended_arrival"]["time_range"]
    assert 0 <= result["recommended_arrival"]["expected_congestion"]["score"] <= 100
    assert [slot["time"] for slot in result["hourly_congestion"]] == [
        "18:00~19:00",
        "19:00~20:00",
        "20:00~21:00",
    ]
    for slot in result["hourly_congestion"]:
        assert 0 <= slot["festival_congestion"]["score"] <= 100
        assert set(slot["nearby_1km_category_congestion"]) == {
            "restaurants",
            "cafes",
            "parking_lots",
        }
        for category in slot["nearby_1km_category_congestion"].values():
            assert "places" not in category
    assert result["data_metadata"] == METADATA


def test_predict_date_rejects_unsupported_festival_name():
    response = TestClient(app).post(
        "/predict/date",
        json={
            "festival_name": "지원하지 않는 축제",
            "date": "2026-08-07",
        },
    )

    assert response.status_code == 422


def test_predict_date_returns_400_outside_festival_period(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/date",
        json={
            "festival_name": "부산바다축제",
            "date": "2026-08-08",
        },
    )

    assert response.status_code == 400
