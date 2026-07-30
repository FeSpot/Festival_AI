import importlib

import pandas as pd
import pytest

from src.config import MODEL_PATH
from src.predict import predict_festival_and_nearby


def test_train_model_module_imports_with_package_mode():
    importlib.import_module("src.train_model")


def test_predict_smoke_with_trained_festival_demo_input():
    if not MODEL_PATH.exists():
        pytest.skip("trained model is not available")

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
    }
    nearby = pd.DataFrame(
        [
            {
                "place_name": "다대포해수욕장역 주변",
                "category": "교통",
                "distance_m": 300,
                "map_x": 128.965,
                "map_y": 35.048,
                "place_url": "https://place.map.kakao.com/1",
            }
        ]
    )

    result = predict_festival_and_nearby(festival, nearby)

    assert result["festival_name"] == "부산바다축제"
    assert len(result["predictions"]) == 1
    score = result["predictions"][0]["festival_congestion"]["score"]
    assert 0 <= score <= 100
    assert result["festival_location"] == {
        "longitude": 128.9666,
        "latitude": 35.0475,
    }
    assert result["arrival_recommendations"][0]["recommended_arrival_time"] == "19:00"
    category_result = result["predictions"][0][
        "nearby_1km_category_congestion"
    ]
    assert set(category_result) == {"restaurants", "cafes", "parking_lots"}
    nearby_result = result["predictions"][0]["nearby_1km_congestion"][0]
    assert nearby_result["longitude"] == 128.965
    assert nearby_result["latitude"] == 35.048
    assert nearby_result["place_url"] == "https://place.map.kakao.com/1"
