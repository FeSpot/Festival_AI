from datetime import datetime, timedelta

import pytest
import requests

from src import parking_live


NOW = datetime(2026, 7, 30, 13, 35, tzinfo=parking_live.KST)


def _official_payload(items):
    return {
        "header": {"resultCode": "00", "resultMsg": "NORMAL_CODE"},
        "body": {"items": {"item": items}},
    }


def _portal_payload(items, date_time="2026-07-30 13:32:00"):
    return {
        "dateTime": date_time,
        "result": True,
        "message": "요청에 성공 하였습니다.",
        "data": items,
    }


class FakeResponse:
    def __init__(self, payload=None, *, json_error=False):
        self.payload = payload
        self.json_error = json_error

    def raise_for_status(self):
        return None

    def json(self):
        if self.json_error:
            raise ValueError("not json")
        return self.payload


def test_congestion_level_boundaries_match_existing_four_levels():
    assert parking_live.parking_congestion_level(0) == "여유"
    assert parking_live.parking_congestion_level(30) == "여유"
    assert parking_live.parking_congestion_level(30.1) == "보통"
    assert parking_live.parking_congestion_level(60) == "보통"
    assert parking_live.parking_congestion_level(60.1) == "혼잡"
    assert parking_live.parking_congestion_level(80) == "혼잡"
    assert parking_live.parking_congestion_level(80.1) == "매우 혼잡"
    assert parking_live.parking_congestion_level(100) == "매우 혼잡"


def test_parse_official_response_calculates_occupancy_and_freshness():
    result = parking_live.parse_official_parking_response(
        _official_payload(
            [
                {
                    "parkgcd": "P001",
                    "parknm": "센텀 공영주차장",
                    "parkingcnt": "72",
                    "curravacnt": "28",
                    "maxcnt": "100",
                    "lastupdatetime": "2026-07-30 13:30:00",
                },
                {
                    "parkgcd": "P002",
                    "parknm": "반송 공영주차장",
                    "parkingcnt": "12",
                    "curravacnt": "88",
                    "maxcnt": "100",
                    "lastupdatetime": "2026-07-30 12:00:00",
                },
            ]
        ),
        now=NOW,
    )

    assert result[0] == {
        "parking_id": "P001",
        "parking_name": "센텀 공영주차장",
        "parking_count": 72,
        "available_count": 28,
        "max_count": 100,
        "occupancy_score": 72.0,
        "congestion_level": "혼잡",
        "updated_at": "2026-07-30T13:30:00+09:00",
        "age_seconds": 300,
        "freshness": "fresh",
        "is_fresh": True,
        "source": parking_live.OFFICIAL_SOURCE,
        "source_url": parking_live.OFFICIAL_DATASET_URL,
    }
    assert result[1]["occupancy_score"] == 12.0
    assert result[1]["congestion_level"] == "여유"
    assert result[1]["freshness"] == "stale"
    assert result[1]["is_fresh"] is False


def test_parse_official_response_supports_wrapper_single_item_and_fallbacks():
    payload = {
        "response": _official_payload(
            {
                "parkgcd": "P003",
                "parknm": "가용면 기반 주차장",
                "parkingcnt": "",
                "curravacnt": "20",
                "maxcnt": "80",
                "lastupdatetime": "20260730133000",
            }
        )
    }

    result = parking_live.parse_official_parking_response(payload, now=NOW)

    assert result[0]["parking_count"] == 60
    assert result[0]["available_count"] == 20
    assert result[0]["max_count"] == 80
    assert result[0]["occupancy_score"] == 75.0
    assert result[0]["congestion_level"] == "혼잡"


def test_parse_official_response_uses_current_plus_available_without_max():
    payload = _official_payload(
        {
            "parkgcd": "P004",
            "parknm": "총면 결측 주차장",
            "parkingcnt": "40",
            "curravacnt": "10",
            "maxcnt": None,
            "lastupdatetime": "invalid",
        }
    )

    result = parking_live.parse_official_parking_response(payload, now=NOW)

    assert result[0]["max_count"] == 50
    assert result[0]["occupancy_score"] == 80.0
    assert result[0]["freshness"] == "unknown"
    assert result[0]["updated_at"] is None
    assert result[0]["is_fresh"] is False


def test_parse_official_response_skips_malformed_or_unscorable_items():
    payload = _official_payload(
        [
            "not-an-object",
            {
                "parkgcd": "",
                "parknm": "",
                "parkingcnt": "1",
                "curravacnt": "1",
                "maxcnt": "2",
            },
            {
                "parkgcd": "P005",
                "parknm": "잘못된 숫자",
                "parkingcnt": "NaN",
                "curravacnt": "-1",
                "maxcnt": "0",
            },
        ]
    )

    assert parking_live.parse_official_parking_response(payload, now=NOW) == []
    assert parking_live.parse_official_parking_response(None, now=NOW) == []
    assert parking_live.parse_official_parking_response(
        {"header": {"resultCode": "99"}, "body": {}},
        now=NOW,
    ) == []


def test_official_parser_clamps_inconsistent_count_to_100():
    payload = _official_payload(
        {
            "parkgcd": "P006",
            "parknm": "일시적 과점유",
            "parkingcnt": "105",
            "curravacnt": "0",
            "maxcnt": "100",
            "lastupdatetime": "2026-07-30T13:35:00+09:00",
        }
    )

    item = parking_live.parse_official_parking_response(payload, now=NOW)[0]

    assert item["parking_count"] == 100
    assert item["occupancy_score"] == 100.0
    assert item["congestion_level"] == "매우 혼잡"


def test_request_official_requires_key_and_positive_timeout_without_calling():
    called = False

    def should_not_call(*args, **kwargs):
        nonlocal called
        called = True

    with pytest.raises(
        parking_live.ParkingLiveConfigurationError,
        match="service_key",
    ):
        parking_live.request_official_parking_info(
            "",
            http_get=should_not_call,
        )
    with pytest.raises(
        parking_live.ParkingLiveConfigurationError,
        match="timeout",
    ):
        parking_live.request_official_parking_info(
            "secret",
            timeout=0,
            http_get=should_not_call,
        )
    assert called is False


def test_request_official_sends_expected_params_without_exposing_key():
    captured = {}
    payload = _official_payload([])

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse(payload)

    result = parking_live.request_official_parking_info(
        "secret-key",
        timeout=3,
        http_get=fake_get,
    )

    assert result == payload
    assert captured["url"] == parking_live.OFFICIAL_API_URL
    assert captured["timeout"] == 3
    assert captured["params"] == {
        "serviceKey": "secret-key",
        "pageNo": 1,
        "numOfRows": 100,
        "resultType": "json",
    }


def test_fetch_official_reads_every_page_from_total_count():
    requested_pages = []

    def fake_get(_url, **kwargs):
        page = kwargs["params"]["pageNo"]
        requested_pages.append(page)
        item = {
            "parkgcd": f"P{page}",
            "parknm": f"공영주차장 {page}",
            "parkingcnt": "10",
            "curravacnt": "10",
            "maxcnt": "20",
            "lastupdatetime": "2026-07-30 13:30:00",
        }
        payload = _official_payload([item] * (100 if page == 1 else 1))
        payload["body"]["totalCount"] = 101
        return FakeResponse(payload)

    result = parking_live.fetch_official_live_parking(
        "secret-key",
        now=NOW,
        http_get=fake_get,
    )

    assert requested_pages == [1, 2]
    assert [item["parking_id"] for item in result] == ["P1", "P2"]


def test_official_request_failures_are_empty_or_clear_exception():
    def timeout_get(*args, **kwargs):
        raise requests.Timeout("contains-secret-key")

    assert (
        parking_live.fetch_official_live_parking(
            "secret-key",
            http_get=timeout_get,
        )
        == []
    )
    with pytest.raises(
        parking_live.ParkingLiveRequestError,
        match="Timeout",
    ) as error:
        parking_live.fetch_official_live_parking(
            "secret-key",
            strict=True,
            http_get=timeout_get,
        )
    assert "secret-key" not in str(error.value)


def test_official_non_json_and_api_error_raise_response_error():
    with pytest.raises(
        parking_live.ParkingLiveResponseError,
        match="JSON",
    ):
        parking_live.fetch_official_live_parking(
            "key",
            strict=True,
            http_get=lambda *args, **kwargs: FakeResponse(json_error=True),
        )

    error_payload = {
        "response": {
            "header": {
                "resultCode": "30",
                "resultMsg": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR",
            },
            "body": {},
        }
    }
    with pytest.raises(
        parking_live.ParkingLiveResponseError,
        match="resultCode=30",
    ):
        parking_live.fetch_official_live_parking(
            "key",
            strict=True,
            http_get=lambda *args, **kwargs: FakeResponse(error_payload),
        )

    with pytest.raises(
        parking_live.ParkingLiveResponseError,
        match="header/body",
    ):
        parking_live.fetch_official_live_parking(
            "key",
            strict=True,
            http_get=lambda *args, **kwargs: FakeResponse({}),
        )


def test_parse_public_portal_response_uses_total_available_coordinates_and_note():
    result = parking_live.parse_public_portal_response(
        _portal_payload(
            [
                {
                    "parkingId": 12,
                    "parkingName": "해운대 센텀시티",
                    "lat": "35.17689394287876",
                    "lng": "129.126635257237",
                    "cellCount": 83,
                    "parkCount": 21,
                    "addr": "부산광역시 해운대구",
                    "addrDetail": "센텀중앙로 55",
                }
            ]
        ),
        now=NOW,
    )

    item = result[0]
    assert item["parking_id"] == "12"
    assert item["parking_count"] == 62
    assert item["available_count"] == 21
    assert item["max_count"] == 83
    assert item["occupancy_score"] == 74.7
    assert item["congestion_level"] == "혼잡"
    assert item["latitude"] == 35.1768939
    assert item["longitude"] == 129.1266353
    assert item["address"] == "부산광역시 해운대구 센텀중앙로 55"
    assert item["updated_at"] == "2026-07-30T13:32:00+09:00"
    assert item["source"] == "bisco_public_portal"
    assert "계약과 지속성이 보장되지 않습니다" in item["source_note"]
    assert "개별 주차장 센서 갱신시각" in item["source_note"]


def test_public_portal_parser_rejects_failed_or_invalid_data():
    assert parking_live.parse_public_portal_response(
        {"result": False, "data": [{}]},
        now=NOW,
    ) == []
    assert parking_live.parse_public_portal_response(
        _portal_payload(
            [
                {
                    "parkingId": 1,
                    "parkingName": "총면 없음",
                    "cellCount": 0,
                    "parkCount": 0,
                },
                "invalid",
            ]
        ),
        now=NOW,
    ) == []


def test_request_public_portal_has_timeout_and_clear_failure_modes():
    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse(_portal_payload([]))

    parking_live.request_public_portal_parking_info(
        timeout=2.5,
        http_get=fake_get,
    )
    assert captured == {
        "url": parking_live.PUBLIC_PORTAL_API_URL,
        "timeout": 2.5,
    }

    def timeout_get(*args, **kwargs):
        raise requests.Timeout("timeout")

    assert (
        parking_live.fetch_public_portal_live_parking(
            http_get=timeout_get,
        )
        == []
    )
    with pytest.raises(parking_live.ParkingLiveRequestError):
        parking_live.fetch_public_portal_live_parking(
            strict=True,
            http_get=timeout_get,
        )
    with pytest.raises(
        parking_live.ParkingLiveResponseError,
        match="data 목록",
    ):
        parking_live.fetch_public_portal_live_parking(
            strict=True,
            http_get=lambda *args, **kwargs: FakeResponse({"result": True}),
        )


def test_best_effort_uses_portal_when_official_key_is_missing():
    portal_payload = _portal_payload(
        [
            {
                "parkingId": 1,
                "parkingName": "포털 fallback",
                "cellCount": 100,
                "parkCount": 40,
            }
        ]
    )

    result = parking_live.fetch_best_effort_live_parking(
        "",
        now=NOW,
        portal_http_get=lambda *args, **kwargs: FakeResponse(portal_payload),
    )

    assert result[0]["source"] == "bisco_public_portal"
    assert result[0]["occupancy_score"] == 60.0


def test_best_effort_prefers_official_and_does_not_call_portal():
    called_portal = False

    def portal_should_not_call(*args, **kwargs):
        nonlocal called_portal
        called_portal = True

    official_payload = _official_payload(
        {
            "parkgcd": "P100",
            "parknm": "공식 우선",
            "parkingcnt": 20,
            "curravacnt": 80,
            "maxcnt": 100,
            "lastupdatetime": "2026-07-30 13:34:00",
        }
    )
    result = parking_live.fetch_best_effort_live_parking(
        "key",
        now=NOW,
        official_http_get=lambda *args, **kwargs: FakeResponse(
            official_payload
        ),
        portal_http_get=portal_should_not_call,
    )

    assert result[0]["source"] == parking_live.OFFICIAL_SOURCE
    assert called_portal is False


def test_best_effort_falls_back_after_official_failure_and_can_be_strict():
    portal_payload = _portal_payload(
        [
            {
                "parkingId": 2,
                "parkingName": "공식 장애 후 fallback",
                "cellCount": 50,
                "parkCount": 10,
            }
        ]
    )

    def failed_official(*args, **kwargs):
        raise requests.Timeout("official failed")

    result = parking_live.fetch_best_effort_live_parking(
        "key",
        now=NOW,
        official_http_get=failed_official,
        portal_http_get=lambda *args, **kwargs: FakeResponse(portal_payload),
    )
    assert result[0]["source"] == "bisco_public_portal"

    def failed_portal(*args, **kwargs):
        raise requests.Timeout("portal failed")

    with pytest.raises(
        parking_live.ParkingLiveError,
        match="모두 사용할 수 없습니다",
    ):
        parking_live.fetch_best_effort_live_parking(
            "key",
            strict=True,
            official_http_get=failed_official,
            portal_http_get=failed_portal,
        )


def test_custom_freshness_window_and_invalid_window():
    payload = _official_payload(
        {
            "parkgcd": "P200",
            "parknm": "신선도 경계",
            "parkingcnt": 1,
            "curravacnt": 9,
            "maxcnt": 10,
            "lastupdatetime": "2026-07-30 13:30:00",
        }
    )

    item = parking_live.parse_official_parking_response(
        payload,
        now=NOW,
        fresh_for=timedelta(minutes=4),
    )[0]
    assert item["is_fresh"] is False

    with pytest.raises(ValueError, match="fresh_for"):
        parking_live.parse_official_parking_response(
            payload,
            now=NOW,
            fresh_for=timedelta(seconds=-1),
        )
