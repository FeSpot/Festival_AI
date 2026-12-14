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


def test_empty_tourapi_result_uses_local_festival(monkeypatch, tmp_path):
    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "TOUR_API_KEY", "test")
    monkeypatch.setattr(
        live_data, "search_festivals", lambda *args, **kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(live_data, "load_local_festival", lambda _: dict(FESTIVAL))

    festival, metadata = live_data.get_live_festival("busan_sea_festival")

    assert festival == FESTIVAL
    assert metadata["source"] == "local_master"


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
        "get_local_bus_stops",
        lambda _festival_id: (
            pd.DataFrame(columns=live_data.NEARBY_PLACE_COLUMNS),
            {"source": "test_empty_bus_stops"},
        ),
    )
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
    offline_snapshot = metadata["nearby_places"]["sources"]["kakao"][
        "offline_snapshot"
    ]
    assert offline_snapshot["source"] == "kakao_local_search"
    assert offline_snapshot["complete"] is True
    assert offline_snapshot["csv_row_count"] >= 200
    assert metadata["weather"]["source"] == "festival_default"
    assert metadata["weather"]["is_estimated"] is True
    assert metadata["expected_total_visitors"]["is_estimated"] is True
    assert metadata["parking_live"]["record_count"] == 0


def test_local_bus_stops_load_official_1km_snapshot():
    stops, metadata = live_data.get_local_bus_stops(
        "busan_sea_festival"
    )

    assert len(stops) == 44
    assert stops["distance_m"].between(0, 1000).all()
    assert stops["category"].eq("버스정류장").all()
    assert stops["transport_type"].eq("bus_stop").all()
    assert metadata["count"] == 44
    assert metadata["historical_profile_stop_count"] == 31
    assert metadata["historical_profile_is_live"] is False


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
        frame = pd.DataFrame(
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
        frame.attrs["collection_metadata"] = {
            "complete": True,
            "radius_m": 1000,
            "category_group_count": 5,
            "category_groups": {
                "CE7": {"complete": True, "request_count": 2}
            },
            "request_count": 2,
            "within_radius_place_count": 1,
            "outside_radius_document_count": 0,
            "cross_category_duplicate_count": 0,
        }
        return frame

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
    assert first_meta["complete"] is True
    assert first_meta["request_count"] == 2
    assert first_meta["within_radius_place_count"] == 1
    assert first_meta["category_groups"]["CE7"]["complete"] is True
    assert second_meta["source"] == "kakao_local_search_cache"
    assert second_meta["is_cached"] is True
    assert second_meta["complete"] is True
    cached_payload = live_data._read_cache(
        "busan_sea_festival",
        "kakao_nearby",
    )
    assert cached_payload["schema_version"] == 2
    assert cached_payload["collection_metadata"]["complete"] is True


def test_kakao_nearby_rejects_legacy_metadata_less_cache(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "KAKAO_REST_API_KEY", "test-key")
    live_data._write_cache(
        "busan_sea_festival",
        "kakao_nearby",
        [
            {
                "place_name": "부분 수집 캐시",
                "category": "카페",
                "distance_m": 10,
                "map_x": 128.968,
                "map_y": 35.0464,
                "place_url": "",
            }
        ],
        datetime(2026, 7, 23, 12),
    )
    monkeypatch.setattr(
        live_data,
        "search_kakao_nearby",
        lambda _festival: (_ for _ in ()).throw(RuntimeError("API 실패")),
    )

    places, metadata = live_data.get_kakao_nearby_places(
        "busan_sea_festival",
        FESTIVAL,
        now=datetime(2026, 7, 23, 13),
    )

    assert places.empty
    assert metadata["source"] == "kakao_unavailable"
    assert "부분 수집 캐시" not in places.get(
        "place_name",
        pd.Series(dtype=str),
    ).tolist()
    assert metadata["offline_snapshot"]["complete"] is True
    assert metadata["offline_snapshot"]["csv_row_count"] >= 200


def test_kakao_nearby_can_use_complete_stale_cache_without_api_key(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(live_data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(live_data, "KAKAO_REST_API_KEY", "")
    collection_metadata = {
        "complete": True,
        "request_count": 7,
        "category_groups": {"CE7": {"complete": True}},
        "within_radius_place_count": 1,
    }
    live_data._write_cache(
        "busan_sea_festival",
        "kakao_nearby",
        [
            {
                "place_name": "완전 수집 캐시",
                "category": "카페",
                "distance_m": 10,
                "map_x": 128.968,
                "map_y": 35.0464,
                "place_url": "",
            }
        ],
        datetime(2026, 7, 20, 12),
        schema_version=live_data.KAKAO_CACHE_SCHEMA_VERSION,
        collection_metadata=collection_metadata,
    )

    places, metadata = live_data.get_kakao_nearby_places(
        "busan_sea_festival",
        FESTIVAL,
        now=datetime(2026, 7, 23, 13),
    )

    assert places["place_name"].tolist() == ["완전 수집 캐시"]
    assert metadata["source"] == "kakao_local_search_cache"
    assert metadata["is_cached"] is True
    assert metadata["complete"] is True
    assert metadata["request_count"] == 7


def test_normalize_nearby_places_preserves_collection_metadata():
    places = pd.DataFrame(
        [
            {
                "place_name": "메타데이터 카페",
                "category": "카페",
                "distance_m": 10,
                "map_x": 128.968,
                "map_y": 35.0464,
                "place_url": "",
            }
        ]
    )
    places.attrs["collection_metadata"] = {
        "complete": True,
        "request_count": 2,
    }

    normalized = live_data._normalize_nearby_places(places)

    assert normalized.attrs["collection_metadata"] == {
        "complete": True,
        "request_count": 2,
    }


def test_normalize_nearby_places_keeps_rows_but_clears_malformed_coordinates():
    places = pd.DataFrame(
        [
            {
                "place_name": "위도 누락",
                "category": "음식",
                "distance_m": 100,
                "map_x": 128.968,
            },
            {
                "place_name": "범위 밖 경도",
                "category": "카페",
                "distance_m": 200,
                "map_x": 999,
                "map_y": 35.0464,
            },
            {
                "place_name": "정상 좌표",
                "category": "교통",
                "distance_m": 300,
                "map_x": 128.969,
                "map_y": 35.047,
            },
        ]
    )

    normalized = live_data._normalize_nearby_places(places)

    assert normalized["place_name"].tolist() == [
        "위도 누락",
        "범위 밖 경도",
        "정상 좌표",
    ]
    assert normalized.loc[:1, ["map_x", "map_y"]].isna().all().all()
    assert normalized.loc[2, "map_x"] == 128.969
    assert normalized.loc[2, "map_y"] == 35.047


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
    assert result.iloc[0]["recommendation_eligible"]
    assert (
        result.iloc[0]["recommendation_eligibility_source"]
        == "bisco_public_portal"
    )
    assert (
        result.iloc[0]["recommendation_eligibility_basis"]
        == "public_operator_live_parking_added"
    )


def test_attach_live_parking_keeps_different_name_as_separate_record():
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

    assert len(result) == 2
    assert matched_count == 0
    assert added_count == 1
    official = result[result["place_name"] == "공식 주차장 이름"].iloc[0]
    kakao = result[result["place_name"] == "카카오 주차장 이름"].iloc[0]
    assert kakao["place_url"].endswith("/parking")
    assert not kakao["recommendation_eligible"]
    assert official["live_congestion_score"] == 20.0
    assert official["live_confidence"] == "high"
    assert official["recommendation_eligible"]
    assert (
        official["recommendation_eligibility_source"]
        == "bisco_parking_info_v2"
    )
    assert (
        official["recommendation_eligibility_basis"]
        == "official_openapi_live_parking_added"
    )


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


def test_parking_recommendation_eligibility_keeps_private_places_in_list():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "중앙 공영주차장",
                "category": "주차",
                "distance_m": 100,
            },
            {
                "place_name": "시장 노상주차장",
                "category": "주차",
                "distance_m": 200,
            },
            {
                "place_name": "시민 공공주차장",
                "category": "주차",
                "distance_m": 300,
            },
            {
                "place_name": "도시환승주차장",
                "category": "주차",
                "distance_m": 350,
            },
            {
                "place_name": "다대대우아파트 주차장",
                "category": "주차",
                "distance_m": 400,
            },
            {
                "place_name": "응봉초등학교 주차장",
                "category": "주차",
                "distance_m": 500,
            },
            {
                "place_name": "일광주차장",
                "category": "주차",
                "distance_m": 600,
            },
        ]
    )

    result, matched_count, added_count = (
        live_data.attach_live_parking_to_nearby(
            nearby,
            [],
            FESTIVAL,
        )
    )

    assert len(result) == 7
    assert matched_count == 0
    assert added_count == 0
    eligibility = dict(
        zip(
            result["place_name"],
            result["recommendation_eligible"],
            strict=True,
        )
    )
    assert eligibility == {
        "중앙 공영주차장": True,
        "시장 노상주차장": True,
        "시민 공공주차장": True,
        "도시환승주차장": True,
        "다대대우아파트 주차장": False,
        "응봉초등학교 주차장": False,
        "일광주차장": False,
    }
    private = result[
        result["place_name"] == "다대대우아파트 주차장"
    ].iloc[0]
    assert (
        private["recommendation_eligibility_basis"]
        == "public_access_not_verified"
    )


def test_official_live_parking_does_not_match_private_apartment_parking():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "다대대우아파트 주차장",
                "category": "주차",
                "distance_m": 100,
                "map_x": 128.9681,
                "map_y": 35.0465,
            }
        ]
    )
    record = {
        "parking_id": "P004",
        "parking_name": "다대포 공영주차장",
        "parking_count": 30,
        "available_count": 70,
        "max_count": 100,
        "occupancy_score": 30.0,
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

    assert len(result) == 2
    assert matched_count == 0
    assert added_count == 1
    apartment = result[
        result["place_name"] == "다대대우아파트 주차장"
    ].iloc[0]
    public = result[result["place_name"] == "다대포 공영주차장"].iloc[0]
    assert not apartment["recommendation_eligible"]
    assert public["recommendation_eligible"]
    assert (
        public["recommendation_eligibility_basis"]
        == "official_openapi_live_parking_added"
    )


def test_official_live_parking_does_not_match_unrelated_nearby_name():
    nearby = pd.DataFrame(
        [
            {
                "place_name": "일광주차장",
                "category": "주차",
                "distance_m": 100,
                "map_x": 128.9681,
                "map_y": 35.0465,
            }
        ]
    )
    record = {
        "parking_id": "P005",
        "parking_name": "다대포 공영주차장",
        "occupancy_score": 20.0,
        "congestion_level": "여유",
        "updated_at": "2026-08-07T19:05:00+09:00",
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

    assert matched_count == 0
    assert added_count == 1
    assert set(result["place_name"]) == {
        "일광주차장",
        "다대포 공영주차장",
    }
    unrelated = result[result["place_name"] == "일광주차장"].iloc[0]
    assert not unrelated["recommendation_eligible"]
