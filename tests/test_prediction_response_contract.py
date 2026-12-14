from copy import deepcopy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api


FESTIVAL = {
    "festival_id": "busan_sea_festival",
    "festival_name": "부산바다축제",
    "start_date": "2026-08-07",
    "end_date": "2026-08-07",
    "start_hour": 18,
    "end_hour": 21,
}
METADATA = {"source": "fixture", "nested": {"freshness": "current"}}
TIME_REQUEST = {
    "festival_id": "busan_sea_festival",
    "date": "2026-08-07",
    "time": "19:00",
}
DATE_REQUEST = {"festival_name": "부산바다축제", "date": "2026-08-07"}


def congestion(score=42.5):
    return {"score": score, "level": "moderate", "signal": {"source": "fixture"}}


def place():
    return {
        "place_name": "테스트 식당",
        "category": "음식",
        "distance_m": 120.5,
        "score": None,
        "level": "unknown",
        "parking_breakdown": {"availability": "unverified"},
    }


def category(name, places):
    return {
        "category": name,
        "place_count": len(places),
        "average_score": None,
        "level": "unknown",
        "places": places,
        "detail": {"evidence": "limited"},
    }


def slot(hour="19:00~20:00"):
    return {
        "date": "2026-08-07",
        "time": hour,
        "festival_congestion": congestion(),
        "nearby_1km_summary": {
            "radius_m": 1000,
            "place_count": 1,
            "average_score": None,
            "expected_relative_congestion_index": None,
            "level": "unknown",
            "signal_details": {"sample_count": 0},
        },
        "nearby_1km_congestion": [place()],
        "nearby_1km_category_congestion": {
            "restaurants": category("restaurants", [place()]),
            "cafes": category("cafes", []),
            "parking_lots": category("parking_lots", []),
        },
    }


def prediction():
    return {
        "festival_name": "부산바다축제",
        "predictions": [slot()],
        "arrival_recommendations": [
            {
                "date": "2026-08-07",
                "recommended_arrival_time": "18:00",
                "recommended_arrival_window": "18:00~19:00",
                "main_event_time": "19:00",
                "expected_congestion": congestion(30),
                "reason": "lower expected congestion",
            }
        ],
    }


@pytest.fixture
def mocked_prediction(monkeypatch):
    result = prediction()
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (FESTIVAL.copy(), pd.DataFrame(), deepcopy(METADATA)),
    )
    monkeypatch.setattr(
        api, "predict_festival_and_nearby", lambda *_args, **_kwargs: result
    )
    return result


@pytest.mark.parametrize(
    "path,body,remove",
    [
        ("/predict/time", TIME_REQUEST, "predictions"),
        ("/predict/date", DATE_REQUEST, "arrival_recommendations"),
        ("/predict/date", DATE_REQUEST, "predictions"),
    ],
)
def test_missing_prediction_output_is_server_error(
    mocked_prediction, path, body, remove
):
    mocked_prediction[remove] = []

    response = TestClient(api.app, raise_server_exceptions=False).post(path, json=body)

    assert response.status_code == 500


@pytest.mark.parametrize(
    "path,body,change",
    [
        (
            "/predict/time",
            TIME_REQUEST,
            lambda result: result["predictions"][0].update(festival_congestion=None),
        ),
        (
            "/predict/time",
            TIME_REQUEST,
            lambda result: result["predictions"][0]["nearby_1km_summary"].pop(
                "average_score"
            ),
        ),
        (
            "/predict/time",
            TIME_REQUEST,
            lambda result: result["predictions"][0][
                "nearby_1km_category_congestion"
            ]["restaurants"]["places"][0].pop("score"),
        ),
        (
            "/predict/time",
            TIME_REQUEST,
            lambda result: result["predictions"][0][
                "nearby_1km_category_congestion"
            ].pop("cafes"),
        ),
        (
            "/predict/date",
            DATE_REQUEST,
            lambda result: result["arrival_recommendations"][0].update(
                expected_congestion=None
            ),
        ),
        (
            "/predict/date",
            DATE_REQUEST,
            lambda result: result["predictions"][0].update(festival_congestion=None),
        ),
        (
            "/predict/date",
            DATE_REQUEST,
            lambda result: result["arrival_recommendations"][0][
                "expected_congestion"
            ].pop("score"),
        ),
        (
            "/predict/date",
            DATE_REQUEST,
            lambda result: result["predictions"][0]["festival_congestion"].update(
                score=float("nan")
            ),
        ),
    ],
)
def test_malformed_nested_success_is_server_error(
    mocked_prediction, path, body, change
):
    change(mocked_prediction)

    response = TestClient(api.app, raise_server_exceptions=False).post(path, json=body)

    assert response.status_code == 500


def test_time_response_preserves_full_decoded_json(mocked_prediction):
    expected_slot = mocked_prediction["predictions"][0]
    expected = {
        "festival_id": TIME_REQUEST["festival_id"],
        "festival_name": mocked_prediction["festival_name"],
        "date": TIME_REQUEST["date"],
        "time": TIME_REQUEST["time"],
        "time_range": expected_slot["time"],
        "festival_congestion": expected_slot["festival_congestion"],
        "nearby_1km_summary": expected_slot["nearby_1km_summary"],
        "nearby_1km_congestion": expected_slot["nearby_1km_congestion"],
        "nearby_1km_category_congestion": expected_slot[
            "nearby_1km_category_congestion"
        ],
        "data_metadata": METADATA,
    }

    response = TestClient(api.app).post("/predict/time", json=TIME_REQUEST)

    assert response.status_code == 200
    assert response.json() == expected
    assert "map_x" not in response.json()["nearby_1km_congestion"][0]


def test_time_response_accepts_empty_nearby_lists_and_null_scores(mocked_prediction):
    requested_slot = mocked_prediction["predictions"][0]
    requested_slot["nearby_1km_congestion"] = []
    requested_slot["nearby_1km_summary"]["place_count"] = 0
    requested_slot["nearby_1km_category_congestion"]["restaurants"] = category(
        "restaurants", []
    )

    response = TestClient(api.app).post("/predict/time", json=TIME_REQUEST)

    assert response.status_code == 200
    assert response.json()["nearby_1km_congestion"] == []
    assert response.json()["nearby_1km_summary"]["average_score"] is None


def test_date_response_preserves_nested_extras_and_nonempty_hourly_list(
    mocked_prediction,
):
    mocked_prediction["predictions"].append(slot("20:00~21:00"))
    expected = {
        "festival_id": "busan_sea_festival",
        "festival_name": mocked_prediction["festival_name"],
        "date": DATE_REQUEST["date"],
        "recommended_arrival": {
            "time": "18:00",
            "time_range": "18:00~19:00",
            "main_event_time": "19:00",
            "expected_congestion": congestion(30),
            "reason": "lower expected congestion",
        },
        "hourly_congestion": [
            {"time": item["time"], "festival_congestion": item["festival_congestion"]}
            for item in mocked_prediction["predictions"]
        ],
        "data_metadata": METADATA,
    }

    response = TestClient(api.app).post("/predict/date", json=DATE_REQUEST)

    assert response.status_code == 200
    assert response.json() == expected


@pytest.mark.parametrize(
    "path,body,status",
    [
        ("/predict/time", {**TIME_REQUEST, "date": "2026-08-08"}, 400),
        ("/predict/time", {**TIME_REQUEST, "time": "17:00"}, 400),
        ("/predict/date", {**DATE_REQUEST, "date": "2026-08-08"}, 400),
        ("/predict/time", {**TIME_REQUEST, "time": "19:30"}, 422),
        ("/predict/date", {**DATE_REQUEST, "date": "invalid"}, 422),
    ],
)
def test_request_errors_retain_status(mocked_prediction, path, body, status):
    response = TestClient(api.app).post(path, json=body)

    assert response.status_code == status
