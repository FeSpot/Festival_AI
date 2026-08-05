import math

import pandas as pd

from src import live_data, predict
from src.api import VisitPlanSelection, _build_recommended_route
from src.routing import (
    CoordinateRoutingProvider,
    KakaoMobilityRoutingProvider,
    RoutePoint,
    estimate_route_segment,
)


def test_coordinate_provider_uses_actual_place_to_place_coordinates():
    origin = RoutePoint("출발", longitude=129.0, latitude=35.0)
    destination = RoutePoint("도착", longitude=129.001, latitude=35.0)

    segment = estimate_route_segment(origin, destination)

    assert 91 <= segment["distance_m"] <= 92
    assert segment["duration_seconds"] == round(
        segment["distance_m"] / (4.5 / 3.6)
    )
    assert segment["duration_minutes"] == round(
        segment["duration_seconds"] / 60,
        1,
    )
    assert segment["travel_mode"] == "walking"
    assert segment["route_source"] == "coordinate_haversine"
    assert segment["estimated"] is True
    assert segment["fallback_used"] is False


def test_kakao_provider_normalizes_distance_and_duration():
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "routes": [
                    {"summary": {"distance": 1234, "duration": 321}}
                ]
            }

    def request_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Response()

    provider = KakaoMobilityRoutingProvider(
        "test-key",
        timeout_seconds=1.5,
        request_get=request_get,
    )
    segment = estimate_route_segment(
        RoutePoint("출발", 129.0, 35.0),
        RoutePoint("도착", 129.01, 35.01),
        travel_mode="driving",
        provider=provider,
    )

    assert captured["headers"]["Authorization"] == "KakaoAK test-key"
    assert captured["params"] == {
        "origin": "129.0,35.0",
        "destination": "129.01,35.01",
        "priority": "RECOMMEND",
    }
    assert captured["timeout"] == 1.5
    assert segment["distance_m"] == 1234
    assert segment["duration_seconds"] == 321
    assert segment["duration_minutes"] == 5.3
    assert segment["route_source"] == "kakao_mobility_directions"
    assert segment["estimated"] is False


def test_failed_configured_provider_falls_back_to_coordinates(monkeypatch):
    monkeypatch.setenv("ROUTING_PROVIDER", "kakao")
    monkeypatch.delenv("KAKAO_MOBILITY_REST_API_KEY", raising=False)
    monkeypatch.delenv("KAKAO_REST_API_KEY", raising=False)

    segment = estimate_route_segment(
        RoutePoint("출발", 129.0, 35.0),
        RoutePoint("도착", 129.001, 35.0),
        travel_mode="walking",
    )

    assert segment["requested_provider"] == "kakao"
    assert segment["provider"] == "coordinate"
    assert segment["route_source"] == "coordinate_haversine_fallback"
    assert segment["fallback_used"] is True
    assert segment["fallback_reason"] == "RoutingError"


def test_recommended_route_uses_each_selected_place_as_next_origin():
    candidates = [
        {
            "place_name": "도착 정류장",
            "category": "transport",
            "distance_m": 900,
            "score": 20,
            "longitude": 129.0,
            "latitude": 35.0,
        },
        {
            "place_name": "축제장에 가깝지만 정류장에서 먼 식당",
            "category": "restaurant",
            "distance_m": 10,
            "score": 30,
            "longitude": 129.009,
            "latitude": 35.0,
        },
        {
            "place_name": "정류장에서 가까운 식당",
            "category": "restaurant",
            "distance_m": 900,
            "score": 30,
            "longitude": 129.0001,
            "latitude": 35.0,
        },
    ]

    route = _build_recommended_route(
        VisitPlanSelection(
            arrival_mode="public_transport",
            stops=["restaurant"],
        ),
        candidates,
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.01, "latitude": 35.0},
        festival_name="부산바다축제",
        route_provider=CoordinateRoutingProvider(),
    )

    assert route["steps"][1]["place"]["place_name"] == (
        "정류장에서 가까운 식당"
    )
    assert route["route_status"] == "complete"
    assert len(route["segments"]) == 2
    first_segment = route["segments"][0]
    assert first_segment["from"]["name"] == "도착 정류장"
    assert first_segment["to"]["name"] == "정류장에서 가까운 식당"
    assert first_segment["distance_m"] < 10
    assert route["steps"][0]["distance_m"] == first_segment["distance_m"]
    assert route["segments"][1]["to"]["purpose"] == "festival"
    assert math.isclose(
        route["total_distance_m"],
        sum(segment["distance_m"] for segment in route["segments"]),
        abs_tol=0.1,
    )


def test_recommended_route_keeps_lower_congestion_ahead_of_distance():
    route = _build_recommended_route(
        VisitPlanSelection(stops=["restaurant"]),
        [
            {
                "place_name": "먼 저혼잡 식당",
                "category": "restaurant",
                "distance_m": 900,
                "score": 10,
                "longitude": 129.0,
                "latitude": 35.0,
            },
            {
                "place_name": "가까운 고혼잡 식당",
                "category": "restaurant",
                "distance_m": 10,
                "score": 20,
                "longitude": 129.0099,
                "latitude": 35.0,
            },
        ],
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.01, "latitude": 35.0},
    )

    assert route["steps"][0]["place"]["place_name"] == "먼 저혼잡 식당"
    assert "점수가 같을 때" in route["ranking_detail"]


def test_equal_score_prefers_coordinate_backed_complete_route():
    route = _build_recommended_route(
        VisitPlanSelection(stops=["restaurant"]),
        [
            {
                "place_name": "좌표 없는 더 가까운 식당",
                "category": "restaurant",
                "distance_m": 1,
                "score": 10,
            },
            {
                "place_name": "좌표 있는 식당",
                "category": "restaurant",
                "distance_m": 100,
                "score": 10,
                "longitude": 129.0099,
                "latitude": 35.0,
            },
        ],
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.01, "latitude": 35.0},
    )

    assert route["steps"][0]["place"]["place_name"] == "좌표 있는 식당"
    assert route["route_status"] == "complete"
    assert route["total_distance_m"] is not None


def test_coordinate_less_legacy_places_keep_selection_and_mark_route_unknown():
    route = _build_recommended_route(
        VisitPlanSelection(
            arrival_mode="public_transport",
            stops=["restaurant"],
        ),
        [
            {
                "place_name": "좌표 없는 정류장",
                "category": "transport",
                "distance_m": 100,
                "score": 10,
            },
            {
                "place_name": "좌표 없는 식당",
                "category": "restaurant",
                "distance_m": 200,
                "score": 20,
            },
        ],
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.01, "latitude": 35.0},
    )

    assert [step["status"] for step in route["steps"]] == [
        "available",
        "available",
    ]
    assert route["route_status"] == "unavailable"
    assert route["total_distance_m"] is None
    assert all(
        segment["route_source"] == "coordinates_unavailable"
        for segment in route["segments"]
    )


def test_normalized_malformed_offline_coordinate_becomes_unavailable_route(
    monkeypatch,
):
    class ConstantPipeline:
        def predict(self, frame):
            return [50.0] * len(frame)

    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: {
            "pipeline": ConstantPipeline(),
            "numeric_features": [],
            "categorical_features": [],
        },
    )
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2026-08-07",
        "end_date": "2026-08-07",
        "start_hour": 18,
        "end_hour": 20,
        "main_event_hour": 19,
        "map_x": 129.01,
        "map_y": 35.0,
    }
    nearby = live_data._normalize_nearby_places(
        pd.DataFrame(
            [
                {
                    "place_name": "위도 누락 정류장",
                    "category": "transport",
                    "distance_m": 100,
                    "map_x": 129.0,
                }
            ]
        )
    )

    prediction = predict.predict_festival_and_nearby(
        festival,
        nearby,
        include_route_candidates=True,
        target_date="2026-08-07",
        target_hour=19,
    )
    route = _build_recommended_route(
        VisitPlanSelection(arrival_mode="public_transport"),
        prediction["predictions"][0]["_route_candidates"],
        date="2026-08-07",
        time="19:00",
        festival_location=prediction["festival_location"],
    )

    assert route["steps"][0]["status"] == "available"
    assert route["route_status"] == "unavailable"
    assert route["segments"][0]["route_source"] == "coordinates_unavailable"


def test_partial_route_exposes_available_subtotal_without_complete_total():
    route = _build_recommended_route(
        VisitPlanSelection(
            arrival_mode="public_transport",
            stops=["restaurant", "cafe"],
        ),
        [
            {
                "place_name": "정류장",
                "category": "transport",
                "distance_m": 100,
                "score": 10,
                "longitude": 129.0,
                "latitude": 35.0,
            },
            {
                "place_name": "좌표 없는 식당",
                "category": "restaurant",
                "distance_m": 200,
                "score": 20,
            },
            {
                "place_name": "카페",
                "category": "cafe",
                "distance_m": 300,
                "score": 30,
                "longitude": 129.005,
                "latitude": 35.0,
            },
        ],
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.01, "latitude": 35.0},
    )

    assert route["route_status"] == "partial"
    assert route["segment_count"] == 3
    assert route["available_segment_count"] == 1
    assert route["available_distance_subtotal_m"] is not None
    assert route["available_duration_subtotal_seconds"] is not None
    assert route["total_distance_m"] is None
    assert route["total_duration_seconds"] is None
    assert route["total_duration_minutes"] is None


def test_visit_plan_travel_mode_controls_segment_duration():
    route = _build_recommended_route(
        VisitPlanSelection(stops=["cafe"], travel_mode="driving"),
        [
            {
                "place_name": "카페",
                "category": "cafe",
                "distance_m": 100,
                "score": 20,
                "longitude": 129.0,
                "latitude": 35.0,
            }
        ],
        date="2026-08-07",
        time="18:00",
        festival_location={"longitude": 129.001, "latitude": 35.0},
        route_provider=CoordinateRoutingProvider(),
    )

    segment = route["segments"][0]
    assert segment["travel_mode"] == "driving"
    assert segment["duration_seconds"] == round(
        segment["distance_m"] / (24 / 3.6)
    )
