import pandas as pd
import pytest

from src.collect_bus_stops import load_bus_stops_for_festival
from src.collect_tourapi import keep_supported_festivals
from src.config import RAW_DIR, SUPPORTED_FESTIVALS
from src.predict import (
    _recalculate_coordinate_distances,
    predict_festival_and_nearby,
)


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


def test_coordinate_distance_replaces_supplied_distance_and_filters_radius():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "좌표상 내부",
                "category": "교통",
                "distance_m": 9999,
                "map_x": 129.0,
                "map_y": 35.0005,
            },
            {
                "place_name": "좌표상 외부",
                "category": "교통",
                "distance_m": 1,
                "map_x": 129.0,
                "map_y": 35.02,
            },
            {
                "place_name": "좌표 없음",
                "category": "교통",
                "distance_m": 500,
            },
        ]
    )

    result = _recalculate_coordinate_distances(
        nearby,
        festival_longitude=129.0,
        festival_latitude=35.0,
    )

    assert result["place_name"].tolist() == ["좌표상 내부", "좌표 없음"]
    assert result.iloc[0]["distance_m"] == pytest.approx(55.6, abs=0.2)
    assert result.iloc[1]["distance_m"] == 500


def test_coordinate_distance_rejects_incomplete_coordinate_pair():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "불완전 좌표",
                "category": "교통",
                "distance_m": 100,
                "map_x": 129.0,
            }
        ]
    )

    with pytest.raises(ValueError, match="함께 제공"):
        _recalculate_coordinate_distances(
            nearby,
            festival_longitude=129.0,
            festival_latitude=35.0,
        )


def test_prediction_excludes_coordinate_backed_place_outside_radius(
    monkeypatch,
):
    class ConstantPipeline:
        def predict(self, frame):
            return [50.0] * len(frame)

    monkeypatch.setattr(
        "src.predict.load_model",
        lambda: {
            "pipeline": ConstantPipeline(),
            "numeric_features": [],
            "categorical_features": [],
        },
    )
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2025-08-01",
        "days": 1,
        "start_hour": 8,
        "end_hour": 9,
        "main_event_hour": 8,
        "map_x": 129.0,
        "map_y": 35.0,
    }
    nearby = pd.DataFrame(
        [
            {
                "place_name": "좌표상 내부",
                "category": "교통",
                "distance_m": 9999,
                "map_x": 129.0,
                "map_y": 35.0005,
            },
            {
                "place_name": "좌표상 외부",
                "category": "교통",
                "distance_m": 1,
                "map_x": 129.0,
                "map_y": 35.02,
            },
        ]
    )

    result = predict_festival_and_nearby(
        festival,
        nearby,
        include_all_nearby=True,
    )
    slot = result["predictions"][0]

    assert slot["nearby_1km_summary"]["place_count"] == 1
    assert [
        item["place_name"] for item in slot["nearby_1km_congestion"]
    ] == ["좌표상 내부"]
    assert slot["nearby_1km_congestion"][0]["distance_m"] == pytest.approx(
        55.6,
        abs=0.2,
    )


def test_prediction_attaches_hourly_bus_profiles(monkeypatch):
    class ConstantPipeline:
        def predict(self, frame):
            return [50.0] * len(frame)

    monkeypatch.setattr(
        "src.predict.load_model",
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
        "days": 1,
        "start_hour": 19,
        "end_hour": 20,
        "main_event_hour": 19,
        "map_x": 128.9680332493,
        "map_y": 35.0464195263,
    }

    result = predict_festival_and_nearby(
        festival,
        load_bus_stops_for_festival("busan_sea_festival"),
        include_all_nearby=True,
        max_nearby_places=None,
    )
    items = result["predictions"][0]["nearby_1km_congestion"]
    scored = [
        item
        for item in items
        if item["source"] == "bus_boarding_profile_20230731"
    ]

    assert len(items) == 44
    assert len(scored) == 31
    assert all(item["measurement_type"] == "proxy" for item in scored)
    assert all(item["distance_verified"] for item in items)
    assert all(item["transport_type"] == "bus_stop" for item in items)
    assert all(item["stop_id"] for item in items)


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
