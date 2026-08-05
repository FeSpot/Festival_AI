import pandas as pd
from fastapi.testclient import TestClient

from src import api, predict
from src.api import app


class _CountingPipeline:
    def __init__(self):
        self.batch_sizes = []

    def predict(self, frame: pd.DataFrame):
        self.batch_sizes.append(len(frame))
        return [50] * len(frame)


def _festival():
    return {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2026-08-07",
        "end_date": "2026-08-09",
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


def test_many_place_predictions_use_one_model_batch(monkeypatch):
    pipeline = _CountingPipeline()
    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: {
            "pipeline": pipeline,
            "numeric_features": [],
            "categorical_features": [],
        },
    )
    nearby = pd.DataFrame(
        [
            {
                "place_name": f"교통 지점 {index}",
                "category": "교통",
                "distance_m": 100,
                "map_x": 128.968,
                "map_y": 35.046,
            }
            for index in range(100)
        ]
    )

    result = predict.predict_festival_and_nearby(
        _festival(),
        nearby,
        target_date="2026-08-08",
        max_nearby_places=None,
    )

    assert len(result["predictions"]) == 3
    assert pipeline.batch_sizes == [3, 300]


def test_predict_date_limits_prediction_rows_to_requested_date(monkeypatch):
    captured_calls = []
    metadata = {"nearby_places": {"source": "test"}}
    monkeypatch.setattr(
        api,
        "build_live_prediction_input",
        lambda *_args, **_kwargs: (_festival(), pd.DataFrame(), metadata),
    )

    def fake_predict(_festival_input, _nearby_places, **kwargs):
        captured_calls.append(kwargs)
        return {
            "festival_name": "부산바다축제",
            "festival_location": {"longitude": 128.968, "latitude": 35.046},
            "arrival_recommendations": [
                {
                    "date": "2026-08-08",
                    "recommended_arrival_time": "18:00",
                    "recommended_arrival_window": "18:00~19:00",
                    "main_event_time": "19:00",
                    "expected_congestion": {"score": 30, "level": "여유"},
                    "reason": "test",
                }
            ],
            "predictions": [
                {
                    "date": "2026-08-08",
                    "time": "18:00~19:00",
                    "festival_congestion": {"score": 30, "level": "여유"},
                }
            ],
        }

    monkeypatch.setattr(api, "predict_festival_and_nearby", fake_predict)

    response = TestClient(app).post(
        "/predict/date",
        json={"festival_name": "부산바다축제", "date": "2026-08-08"},
    )

    assert response.status_code == 200
    assert len(captured_calls) == 1
    assert captured_calls[0]["target_date"] == "2026-08-08"
    assert "target_hour" not in captured_calls[0]
