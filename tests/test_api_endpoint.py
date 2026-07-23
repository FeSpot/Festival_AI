import pandas as pd
from fastapi.testclient import TestClient

from src import api
from src.api import app


def test_predict_endpoint_returns_one_requested_slot():
    client = TestClient(app)
    response = client.post(
        "/predict",
        json={
            "festival_id": "busan_sea_festival",
            "festival_name": "부산바다축제",
            "eventstartdate": "20250801",
            "eventenddate": "20250801",
            "start_hour": 19,
            "end_hour": 20,
            "map_x": 128.9666,
            "map_y": 35.0475,
            "nearby_places": [],
        },
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1


def test_auto_predict_endpoint_adds_source_metadata(monkeypatch):
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "eventstartdate": "20250801",
        "eventenddate": "20250801",
        "start_hour": 19,
        "end_hour": 20,
        "map_x": 128.9666,
        "map_y": 35.0475,
        "expected_total_visitors": 80000,
        "main_event_hour": 19,
        "temperature": 29,
        "rain_mm": 0,
        "weather_by_hour": [],
    }
    metadata = {
        "festival": {"source": "local_master"},
        "weather": {"source": "festival_default", "is_estimated": True},
        "nearby_places": {"source": "local_csv"},
        "expected_total_visitors": {"is_estimated": True},
    }
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (festival, pd.DataFrame(), metadata),
    )

    response = TestClient(app).post(
        "/predict/auto",
        json={"festival_id": "busan_sea_festival"},
    )

    assert response.status_code == 200
    assert response.json()["data_metadata"] == metadata
