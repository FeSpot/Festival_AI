import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api import (
    VisitPlanSelection,
    _build_recommended_route,
    app,
)


def test_visit_plan_options_define_single_transport_and_multiple_stops():
    response = TestClient(app).get("/visit-plan/options")

    assert response.status_code == 200
    groups = {
        group["id"]: group
        for group in response.json()["groups"]
    }
    assert groups["arrival_mode"]["selection_type"] == "single"
    assert groups["stops"]["selection_type"] == "multiple"
    assert response.json()["operating_hours_used"] is False


def test_visit_plan_accepts_restaurant_and_cafe_together():
    selection = VisitPlanSelection(
        arrival_mode="parking",
        stops=["restaurant", "cafe"],
    )

    assert selection.arrival_mode == "parking"
    assert selection.stops == ["restaurant", "cafe"]


def test_visit_plan_rejects_duplicate_stops():
    with pytest.raises(ValidationError, match="각각 한 번"):
        VisitPlanSelection(stops=["cafe", "cafe"])


def test_visit_plan_rejects_multiple_transport_values():
    with pytest.raises(ValidationError):
        VisitPlanSelection(
            arrival_mode=["parking", "public_transport"],
        )


def test_route_uses_low_congestion_then_short_distance_without_hours():
    selection = VisitPlanSelection(
        arrival_mode="parking",
        stops=["restaurant", "cafe"],
    )
    candidates = [
        {
            "place_name": "혼잡한 주차장",
            "category": "주차",
            "distance_m": 50,
            "score": 80,
            "level": "혼잡",
        },
        {
            "place_name": "여유 주차장",
            "category": "주차",
            "distance_m": 300,
            "score": 20,
            "level": "여유",
            "measurement_type": "observed",
            "source": "bisco_parking_info_v2",
            "confidence": "high",
            "observed_at": "2026-08-07T16:05:00+09:00",
            "freshness_seconds": 120,
            "available_spaces": 80,
            "capacity": 100,
        },
        {
            "place_name": "가까운 식당",
            "category": "음식",
            "distance_m": 100,
            "score": 40,
            "level": "보통",
            "place_url": "https://place.map.kakao.com/restaurant",
        },
        {
            "place_name": "먼 식당",
            "category": "음식",
            "distance_m": 500,
            "score": 40,
            "level": "보통",
        },
        {
            "place_name": "카페",
            "category": "카페",
            "distance_m": 200,
            "score": 30,
            "level": "여유",
        },
    ]

    route = _build_recommended_route(
        selection,
        candidates,
        date="2026-08-07",
        time="16:00",
    )

    assert route["operating_hours_used"] is False
    assert [step["place"]["place_name"] for step in route["steps"]] == [
        "여유 주차장",
        "가까운 식당",
        "카페",
    ]
    assert all(
        "hours" not in key
        for step in route["steps"]
        for key in (step["place"] or {})
    )
    parking = route["steps"][0]["place"]
    assert parking["measurement_type"] == "observed"
    assert parking["source"] == "bisco_parking_info_v2"
    assert parking["available_spaces"] == 80
    assert parking["capacity"] == 100
