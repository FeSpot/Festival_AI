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
            "place_url": "https://place.map.kakao.com/restaurant",
        },
        {
            "place_name": "테스트 카페",
            "category": "카페",
            "distance_m": 220.0,
            "map_x": 128.9671,
            "map_y": 35.0480,
            "place_url": "https://place.map.kakao.com/cafe",
        },
        {
            "place_name": "테스트 공영주차장",
            "category": "주차",
            "distance_m": 320.0,
            "map_x": 128.9669,
            "map_y": 35.0485,
            "place_url": "https://place.map.kakao.com/parking",
            "recommendation_eligible": True,
            "recommendation_eligibility_source": "place_name",
            "recommendation_eligibility_basis": (
                "explicit_public_parking_designation:공영"
            ),
        },
        {
            "place_name": "다대포해수욕장역",
            "category": "교통",
            "distance_m": 300.0,
            "map_x": 128.9659,
            "map_y": 35.0483,
        },
    ]
)

METADATA = {
    "nearby_places": {
        "source": "kakao_local_search",
        "count": 4,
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
    assert result["nearby_1km_summary"]["radius_m"] == 1000
    assert result["nearby_1km_summary"]["place_count"] == 4
    assert 0 <= result["nearby_1km_summary"]["average_score"] <= 100
    assert len(result["nearby_1km_congestion"]) == 4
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


def test_predict_time_returns_all_collected_places(monkeypatch):
    place_count = 1001
    many_places = pd.DataFrame(
        [
            {
                "place_name": f"전체 식당 {index}",
                "category": "음식",
                "distance_m": (index % 1000) + 1,
                "map_x": 128.9684,
                "map_y": 35.0472,
            }
            for index in range(place_count)
        ]
    )
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (
            FESTIVAL.copy(),
            many_places,
            METADATA.copy(),
        ),
    )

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
    assert result["nearby_1km_summary"]["place_count"] == place_count
    assert len(result["nearby_1km_congestion"]) == place_count
    restaurants = result["nearby_1km_category_congestion"]["restaurants"]
    assert restaurants["place_count"] == place_count
    assert len(restaurants["places"]) == place_count


def test_predict_time_builds_single_transport_and_multiple_stop_route(
    monkeypatch,
):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-07",
            "time": "19:00",
            "visit_plan": {
                "arrival_mode": "public_transport",
                "stops": ["restaurant", "cafe"],
            },
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["selected_visit_plan"] == {
        "arrival_mode": "public_transport",
        "stops": ["restaurant", "cafe"],
    }
    route = result["recommended_route"]
    assert route["operating_hours_used"] is False
    assert [step["purpose"] for step in route["steps"]] == [
        "public_transport",
        "restaurant",
        "cafe",
    ]
    assert all(step["status"] == "available" for step in route["steps"])
    assert route["steps"][1]["place"]["place_url"].endswith("/restaurant")
    assert route["steps"][2]["place"]["place_url"].endswith("/cafe")
    assert route["route_status"] == "complete"
    assert route["segments"][-1]["to"]["purpose"] == "festival"
    assert route["segments"][-1]["to"]["name"] == "부산바다축제"
    assert all(segment["distance_m"] >= 0 for segment in route["segments"])


def test_predict_time_parking_route_excludes_private_parking(monkeypatch):
    places = pd.concat(
        [
            NEARBY_PLACES,
            pd.DataFrame(
                [
                    {
                        "place_name": "다대대우아파트 주차장",
                        "category": "주차",
                        "distance_m": 10.0,
                        "map_x": 128.9681,
                        "map_y": 35.0465,
                        "place_url": (
                            "https://place.map.kakao.com/private-parking"
                        ),
                        "recommendation_eligible": False,
                        "recommendation_eligibility_source": (
                            "place_inventory"
                        ),
                        "recommendation_eligibility_basis": (
                            "public_access_not_verified"
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (
            FESTIVAL.copy(),
            places,
            METADATA.copy(),
        ),
    )

    response = TestClient(app).post(
        "/predict/time",
        json={
            "festival_id": "busan_sea_festival",
            "date": "2026-08-07",
            "time": "19:00",
            "visit_plan": {"arrival_mode": "parking"},
        },
    )

    assert response.status_code == 200
    result = response.json()
    parking_places = {
        item["place_name"]: item
        for item in result["nearby_1km_congestion"]
        if item["category"] == "주차"
    }
    assert "다대대우아파트 주차장" not in parking_places
    category_parking_names = {
        item["place_name"]
        for item in result["nearby_1km_category_congestion"][
            "parking_lots"
        ]["places"]
    }
    assert "다대대우아파트 주차장" not in category_parking_names
    parking_step = result["recommended_route"]["steps"][0]
    assert parking_step["status"] == "available"
    assert parking_step["place"]["place_name"] == "테스트 공영주차장"
    assert parking_step["place"]["recommendation_eligible"] is True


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
        assert set(slot) == {"time", "festival_congestion"}
        assert 0 <= slot["festival_congestion"]["score"] <= 100
    assert result["data_metadata"] == METADATA


def test_predict_date_returns_route_for_selected_visit_plan(monkeypatch):
    _mock_live_input(monkeypatch)

    response = TestClient(app).post(
        "/predict/date",
        json={
            "festival_name": "부산바다축제",
            "date": "2026-08-07",
            "visit_plan": {
                "arrival_mode": "parking",
                "stops": ["restaurant", "cafe"],
            },
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["recommended_route"]["basis"]["time"] == (
        result["recommended_arrival"]["time"]
    )
    assert [
        step["purpose"]
        for step in result["recommended_route"]["steps"]
    ] == ["parking", "restaurant", "cafe"]
    assert result["recommended_route"]["operating_hours_used"] is False
    assert result["recommended_route"]["route_status"] == "complete"
    assert result["recommended_route"]["segments"][-1]["to"][
        "purpose"
    ] == "festival"
    parking_step = result["recommended_route"]["steps"][0]
    assert parking_step["status"] == "available"
    assert parking_step["place"]["recommendation_eligible"] is True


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
