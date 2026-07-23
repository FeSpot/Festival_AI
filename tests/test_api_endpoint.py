from fastapi.testclient import TestClient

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
