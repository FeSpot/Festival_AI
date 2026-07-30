from datetime import datetime

import pandas as pd

from src import live_data


FESTIVAL = {
    "festival_id": "busan_sea_festival",
    "festival_name": "부산바다축제",
    "eventstartdate": "20260807",
    "eventenddate": "20260807",
    "start_date": "2026-08-07",
    "end_date": "2026-08-07",
    "days": 1,
    "start_hour": 8,
    "end_hour": 24,
    "map_x": 128.968,
    "map_y": 35.0464,
    "expected_total_visitors": 80000,
    "main_event_hour": 19,
    "temperature": 29,
    "rain_mm": 0,
}


def test_kma_grid_conversion_for_busan():
    assert live_data.lat_lon_to_kma_grid(35.1712, 129.1272) == (100, 77)


def test_extract_kma_weather_filters_event_period_and_parses_rain():
    data = {
        "response": {
            "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
            "body": {
                "items": {
                    "item": [
                        {
                            "fcstDate": "20260807",
                            "fcstTime": "1900",
                            "category": "TMP",
                            "fcstValue": "27",
                        },
                        {
                            "fcstDate": "20260807",
                            "fcstTime": "1900",
                            "category": "PCP",
                            "fcstValue": "1.0mm 미만",
                        },
                        {
                            "fcstDate": "20260808",
                            "fcstTime": "1900",
                            "category": "TMP",
                            "fcstValue": "28",
                        },
                    ]
                }
            },
        }
    }

    assert live_data._extract_kma_weather(data, FESTIVAL) == [
        {
            "date": "2026-08-07",
            "hour": 19,
            "temperature": 27.0,
            "rain_mm": 0.5,
        }
    ]


def test_live_builder_uses_local_fallback_and_marks_estimates(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "TOUR_API_KEY", "")
    monkeypatch.setattr(live_data, "PUBLIC_DATA_SERVICE_KEY", "")
    monkeypatch.setattr(live_data, "KAKAO_REST_API_KEY", "")
    monkeypatch.setattr(
        live_data,
        "get_live_parking",
        lambda *_args, **_kwargs: (
            [],
            {
                "source": "none",
                "record_count": 0,
                "fresh_count": 0,
                "is_available": False,
            },
        ),
    )
    monkeypatch.setattr(live_data, "load_local_festival", lambda _: dict(FESTIVAL))
    monkeypatch.setattr(
        live_data,
        "load_nearby_places_for_festival",
        lambda _: pd.DataFrame(
            [{"place_name": "다대포역", "category": "교통", "distance_m": 300}]
        ),
    )

    festival, nearby, metadata = live_data.build_live_prediction_input(
        "busan_sea_festival",
        now=datetime(2026, 7, 23, 12),
    )

    assert festival["weather_by_hour"] == []
    assert nearby.iloc[0]["place_name"] == "다대포역"
    assert metadata["festival"]["source"] == "local_master"
    assert (
        metadata["nearby_places"]["sources"]["tourapi_or_local"]["source"]
        == "local_csv"
    )
    assert (
        metadata["nearby_places"]["sources"]["kakao"]["source"]
        == "kakao_not_configured"
    )
    assert metadata["weather"]["source"] == "festival_default"
    assert metadata["weather"]["is_estimated"] is True
    assert metadata["expected_total_visitors"]["is_estimated"] is True
    assert metadata["parking_live"]["record_count"] == 0


def test_weather_cache_for_old_event_is_not_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "PUBLIC_DATA_SERVICE_KEY", "")
    live_data._write_cache(
        "busan_sea_festival",
        "weather",
        [
            {
                "date": "2025-08-01",
                "hour": 19,
                "temperature": 27,
                "rain_mm": 0,
            }
        ],
        datetime(2026, 7, 23, 11),
    )

    weather, metadata = live_data.get_live_weather(
        "busan_sea_festival",
        FESTIVAL,
        now=datetime(2026, 7, 23, 12),
    )

    assert weather == []
    assert metadata["source"] == "festival_default"


def test_kakao_nearby_uses_fresh_cache(monkeypatch, tmp_path):
    calls = 0

    def fake_search(_festival):
        nonlocal calls
        calls += 1
        return pd.DataFrame(
            [
                {
                    "place_name": "캐시 카페",
                    "category": "카페",
                    "distance_m": 100,
                    "map_x": 128.9681,
                    "map_y": 35.0465,
                    "place_url": "https://place.map.kakao.com/cafe",
                }
            ]
        )

    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "KAKAO_REST_API_KEY", "test-key")
    monkeypatch.setattr(live_data, "search_kakao_nearby", fake_search)

    first, first_meta = live_data.get_kakao_nearby_places(
        "busan_sea_festival",
        FESTIVAL,
        now=datetime(2026, 7, 23, 12),
    )
    second, second_meta = live_data.get_kakao_nearby_places(
        "busan_sea_festival",
        FESTIVAL,
        now=datetime(2026, 7, 23, 13),
    )

    assert calls == 1
    assert first.iloc[0]["place_name"] == "캐시 카페"
    assert second.iloc[0]["place_name"] == "캐시 카페"
    assert first_meta["source"] == "kakao_local_search"
    assert second_meta["source"] == "kakao_local_search_cache"
    assert second_meta["is_cached"] is True


def test_merge_nearby_places_deduplicates_and_keeps_closest():
    tourapi = pd.DataFrame(
        [{"place_name": "센텀 카페", "category": "음식", "distance_m": 300}]
    )
    kakao = pd.DataFrame(
        [
            {
                "place_name": "센텀카페",
                "category": "카페",
                "distance_m": 120,
                "map_x": 129.1,
                "map_y": 35.1,
                "place_url": "https://place.map.kakao.com/1",
            },
            {
                "place_name": "센텀 편의점",
                "category": "편의점",
                "distance_m": 80,
                "map_x": 129.2,
                "map_y": 35.2,
            },
        ]
    )

    result = live_data._merge_nearby_places(tourapi, kakao)

    assert list(result["place_name"]) == ["센텀 편의점", "센텀카페"]
    assert list(result["distance_m"]) == [80, 120]
    assert list(result["map_x"]) == [129.2, 129.1]
    assert result.loc[result["place_name"] == "센텀카페", "place_url"].item() == (
        "https://place.map.kakao.com/1"
    )


def test_merge_nearby_places_keeps_map_url_from_duplicate_source():
    closest_without_url = pd.DataFrame(
        [
            {
                "place_name": "중복 식당",
                "category": "음식",
                "distance_m": 100,
                "map_x": 129.1,
                "map_y": 35.1,
            }
        ]
    )
    farther_with_url = pd.DataFrame(
        [
            {
                "place_name": "중복식당",
                "category": "음식",
                "distance_m": 110,
                "map_x": 129.1,
                "map_y": 35.1,
                "place_url": "https://place.map.kakao.com/2",
            }
        ]
    )

    result = live_data._merge_nearby_places(
        closest_without_url,
        farther_with_url,
    )

    assert len(result) == 1
    assert result.iloc[0]["distance_m"] == 100
    assert result.iloc[0]["place_url"] == "https://place.map.kakao.com/2"


def test_merge_nearby_places_keeps_same_name_at_different_coordinates():
    places = pd.DataFrame(
        [
            {
                "place_name": "같은 상호",
                "category": "음식",
                "distance_m": 100,
                "map_x": 129.1,
                "map_y": 35.1,
            },
            {
                "place_name": "같은상호",
                "category": "음식",
                "distance_m": 400,
                "map_x": 129.2,
                "map_y": 35.2,
            },
        ]
    )

    result = live_data._merge_nearby_places(places)

    assert len(result) == 2
    assert result["distance_m"].tolist() == [100, 400]


def test_attach_live_parking_adds_coordinate_record_within_one_kilometer():
    record = {
        "parking_id": "P001",
        "parking_name": "다대포 공영주차장",
        "parking_count": 85,
        "available_count": 15,
        "max_count": 100,
        "occupancy_score": 85.0,
        "congestion_level": "매우 혼잡",
        "updated_at": "2026-08-07T19:05:00+09:00",
        "age_seconds": 120,
        "is_fresh": True,
        "source": "bisco_public_portal",
        "source_url": "https://bsparking.bisco.or.kr/realtimeparking",
        "latitude": 35.0465,
        "longitude": 128.9681,
    }

    result, matched_count, added_count = (
        live_data.attach_live_parking_to_nearby(
            pd.DataFrame(columns=live_data.NEARBY_PLACE_COLUMNS),
            [record],
            FESTIVAL,
        )
    )

    assert matched_count == 0
    assert added_count == 1
    assert result.iloc[0]["category"] == "주차"
    assert result.iloc[0]["live_congestion_score"] == 85.0
    assert result.iloc[0]["live_congestion_level"] == "매우 혼잡"
    assert result.iloc[0]["live_is_fresh"]
    assert result.iloc[0]["live_confidence"] == "medium"
    assert result.iloc[0]["parking_available"] == 15
    assert result.iloc[0]["distance_m"] <= 1000


def test_attach_live_parking_matches_existing_parking_by_coordinate():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "카카오 주차장 이름",
                "category": "주차",
                "distance_m": 100,
                "map_x": 128.9681,
                "map_y": 35.0465,
                "place_url": "https://place.map.kakao.com/parking",
            }
        ]
    )
    record = {
        "parking_id": "P002",
        "parking_name": "공식 주차장 이름",
        "parking_count": 20,
        "available_count": 80,
        "max_count": 100,
        "occupancy_score": 20.0,
        "congestion_level": "여유",
        "updated_at": "2026-08-07T19:05:00+09:00",
        "age_seconds": 60,
        "is_fresh": True,
        "source": "bisco_parking_info_v2",
        "latitude": 35.0465,
        "longitude": 128.9681,
    }

    result, matched_count, added_count = (
        live_data.attach_live_parking_to_nearby(
            nearby,
            [record],
            FESTIVAL,
        )
    )

    assert len(result) == 1
    assert matched_count == 1
    assert added_count == 0
    assert result.iloc[0]["place_url"].endswith("/parking")
    assert result.iloc[0]["live_congestion_score"] == 20.0
    assert result.iloc[0]["live_confidence"] == "high"


def test_attach_live_parking_ignores_coordinate_record_outside_radius():
    record = {
        "parking_id": "P003",
        "parking_name": "먼 주차장",
        "parking_count": 10,
        "available_count": 90,
        "max_count": 100,
        "occupancy_score": 10.0,
        "congestion_level": "여유",
        "updated_at": "2026-08-07T19:05:00+09:00",
        "age_seconds": 60,
        "is_fresh": True,
        "source": "bisco_public_portal",
        "latitude": 35.2,
        "longitude": 129.2,
    }

    result, matched_count, added_count = (
        live_data.attach_live_parking_to_nearby(
            pd.DataFrame(columns=live_data.NEARBY_PLACE_COLUMNS),
            [record],
            FESTIVAL,
        )
    )

    assert result.empty
    assert matched_count == 0
    assert added_count == 0
