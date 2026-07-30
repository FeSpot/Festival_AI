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
