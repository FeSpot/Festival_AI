import pandas as pd
import pytest

from src.collect_tourapi import keep_supported_festivals
from src.config import RAW_DIR, SUPPORTED_FESTIVALS
from src.predict import predict_festival_and_nearby


def test_festival_master_contains_exactly_supported_festivals():
    festival_master = pd.read_csv(RAW_DIR / "festival_master.csv")

    assert dict(
        festival_master[["festival_id", "festival_name"]].itertuples(
            index=False,
            name=None,
        )
    ) == SUPPORTED_FESTIVALS


def test_tourapi_results_are_filtered_and_normalized_to_supported_festivals():
    tourapi_results = pd.DataFrame(
        [
            {"festival_id": "tourapi_1", "festival_name": "제30회 부산바다축제"},
            {"festival_id": "tourapi_2", "festival_name": "해운대 빛축제"},
        ]
    )

    result = keep_supported_festivals(tourapi_results)

    assert result[["festival_id", "festival_name"]].to_dict("records") == [
        {
            "festival_id": "busan_sea_festival",
            "festival_name": "부산바다축제",
        }
    ]


def test_direct_prediction_rejects_unsupported_festival():
    festival = {
        "festival_id": "unsupported",
        "festival_name": "지원하지 않는 축제",
        "start_date": "2025-08-01",
        "days": 1,
        "start_hour": 8,
        "end_hour": 9,
        "map_x": 129,
        "map_y": 35,
    }

    with pytest.raises(ValueError, match="지원하지 않는"):
        predict_festival_and_nearby(festival, pd.DataFrame())


def test_direct_prediction_rejects_place_outside_one_kilometer():
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2025-08-01",
        "days": 1,
        "start_hour": 8,
        "end_hour": 9,
        "main_event_hour": 8,
        "map_x": 128.968,
        "map_y": 35.046,
    }
    nearby = pd.DataFrame(
        [{"place_name": "범위 밖", "category": "기타", "distance_m": 1001}]
    )

    with pytest.raises(ValueError, match="0~1000m"):
        predict_festival_and_nearby(festival, nearby)


@pytest.mark.parametrize(
    "patch,error_message",
    [
        ({"main_event_hour": 9}, "main_event_hour"),
        ({"map_x": 181}, "map_x"),
        ({"map_y": 91}, "map_y"),
    ],
)
def test_direct_prediction_rejects_invalid_time_or_coordinates(
    patch,
    error_message,
):
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2025-08-01",
        "days": 1,
        "start_hour": 8,
        "end_hour": 9,
        "main_event_hour": 8,
        "map_x": 128.968,
        "map_y": 35.046,
    }
    festival.update(patch)

    with pytest.raises(ValueError, match=error_message):
        predict_festival_and_nearby(festival, pd.DataFrame())
