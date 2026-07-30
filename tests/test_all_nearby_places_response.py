import pandas as pd

from src import predict


class _FixedPipeline:
    def predict(self, frame: pd.DataFrame):
        return [50] * len(frame)


def test_prediction_returns_every_collected_place(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: {
            "pipeline": _FixedPipeline(),
            "numeric_features": [],
            "categorical_features": [],
        },
    )
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2026-08-07",
        "end_date": "2026-08-08",
        "start_hour": 18,
        "end_hour": 21,
        "map_x": 128.968,
        "map_y": 35.0464,
        "expected_total_visitors": 80000,
        "main_event_hour": 19,
        "temperature": 29,
        "rain_mm": 0,
    }
    nearby = pd.DataFrame(
        [
            {
                "place_name": f"식당 {index}",
                "category": "음식",
                "distance_m": index + 1,
                "map_x": 128.968,
                "map_y": 35.0464,
            }
            for index in range(25)
        ]
    )

    result = predict.predict_festival_and_nearby(
        festival,
        nearby,
        include_all_nearby=True,
        target_date="2026-08-07",
        target_hour=19,
    )
    assert len(result["predictions"]) == 1
    slot = result["predictions"][0]

    assert slot["nearby_1km_summary"]["place_count"] == 25
    assert len(slot["nearby_1km_congestion"]) == 25
    assert (
        len(
            slot["nearby_1km_category_congestion"]["restaurants"]["places"]
        )
        == 25
    )
