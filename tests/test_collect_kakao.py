from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from src import collect_kakao


FESTIVAL = {
    "festival_id": "busan_film_festival",
    "festival_name": "부산국제영화제",
    "map_x": 129.1272,
    "map_y": 35.1712,
}


def _kakao_item(name, longitude, latitude, *, kakao_id=""):
    return {
        "id": kakao_id,
        "place_name": name,
        "category_group_name": "테스트",
        "road_address_name": "부산광역시 해운대구",
        "x": str(longitude),
        "y": str(latitude),
        "place_url": "https://place.map.kakao.com/1",
    }


def test_search_kakao_nearby_filters_one_kilometer(monkeypatch):
    def fake_request(
        category_group_code,
        *,
        longitude,
        latitude,
        radius_m,
    ):
        return [
            _kakao_item(f"가까운 {category_group_code}", 129.1273, 35.1713),
            _kakao_item(f"먼 {category_group_code}", 129.2, 35.2),
        ]

    monkeypatch.setattr(collect_kakao, "request_kakao_category", fake_request)

    result = collect_kakao.search_kakao_nearby(FESTIVAL)

    assert set(result["place_name"]) == {
        "가까운 FD6",
        "가까운 CE7",
        "가까운 CS2",
        "가까운 PK6",
        "가까운 SW8",
    }
    assert set(result["category"]) == {
        "음식",
        "카페",
        "편의점",
        "주차",
        "대중교통",
    }
    assert result["distance_m"].max() < 1000
    assert result["map_x"].notna().all()
    assert result["map_y"].notna().all()


def test_haversine_distance_is_zero_for_same_point():
    assert collect_kakao.haversine_distance_m(35.1, 129.1, 35.1, 129.1) == 0


def test_request_kakao_category_sends_rest_api_key_and_coordinates(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "documents": [],
                "meta": {
                    "total_count": 0,
                    "pageable_count": 0,
                    "is_end": True,
                },
            }

    def fake_get(url, *, headers, params, timeout):
        captured.update(
            url=url,
            headers=headers,
            params=params,
            timeout=timeout,
        )
        return FakeResponse()

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    assert collect_kakao.request_kakao_category(
        "CS2",
        longitude=129.1272,
        latitude=35.1712,
        radius_m=1000,
    ) == []
    assert captured["headers"] == {
        "Authorization": "KakaoAK rest-api-key",
    }
    assert captured["params"]["category_group_code"] == "CS2"
    assert captured["params"]["x"] == 129.1272
    assert captured["params"]["y"] == 35.1712
    assert captured["params"]["radius"] == 1000
    assert captured["params"]["sort"] == "distance"
    assert captured["params"]["page"] == 1
    assert captured["params"]["size"] == 15


def test_request_kakao_category_reads_all_pages(monkeypatch):
    requested_pages = []

    class FakeResponse:
        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "documents": [
                    _kakao_item(
                        f"장소 {self.page}",
                        129.1272,
                        35.1712,
                        kakao_id=str(self.page),
                    )
                ],
                "meta": {
                    "total_count": 2,
                    "pageable_count": 2,
                    "is_end": self.page == 2,
                },
            }

    def fake_get(url, *, headers, params, timeout):
        requested_pages.append(params["page"])
        return FakeResponse(params["page"])

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    result = collect_kakao.request_kakao_category(
        "FD6",
        longitude=129.1272,
        latitude=35.1712,
        radius_m=1000,
    )

    assert requested_pages == [1, 2]
    assert [item["id"] for item in result] == ["1", "2"]


def test_request_kakao_category_splits_when_result_limit_is_reached(monkeypatch):
    requested_areas = []

    class FakeResponse:
        def __init__(self, params):
            self.params = params

        def raise_for_status(self):
            return None

        def json(self):
            radius = self.params["radius"]
            if radius == 1000:
                return {
                    "documents": [
                        _kakao_item(
                            "루트 결과",
                            129.1272,
                            35.1712,
                            kakao_id="root",
                        )
                    ],
                    "meta": {
                        "total_count": 1000,
                        "pageable_count": 3,
                        "is_end": self.params["page"] == 3,
                    },
                }
            return {
                "documents": [],
                "meta": {
                    "total_count": 0,
                    "pageable_count": 0,
                    "is_end": True,
                },
            }

    def fake_get(url, *, headers, params, timeout):
        requested_areas.append(
            (params["x"], params["y"], params["radius"], params["page"])
        )
        return FakeResponse(params)

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    collect_kakao.request_kakao_category(
        "FD6",
        longitude=129.1272,
        latitude=35.1712,
        radius_m=1000,
    )

    assert len(requested_areas) == 10
    assert requested_areas[0] == (129.1272, 35.1712, 1000, 1)
    assert [area[3] for area in requested_areas[:3]] == [1, 2, 3]
    child_areas = requested_areas[3:]
    assert {area[2] for area in child_areas} == {500}
    assert {area[3] for area in child_areas} == {1}
    assert len({(area[0], area[1]) for area in child_areas}) == 7


def test_request_kakao_category_reads_all_three_exposed_pages(
    monkeypatch,
):
    requested_pages = []

    class FakeResponse:
        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            return None

        def json(self):
            start = (self.page - 1) * 15
            return {
                "documents": [
                    _kakao_item(
                        f"장소 {index}",
                        129.1272,
                        35.1712,
                        kakao_id=str(index),
                    )
                    for index in range(start, start + 15)
                ],
                "meta": {
                    "total_count": 45,
                    "pageable_count": 45,
                    "is_end": self.page == 3,
                },
            }

    def fake_get(url, *, headers, params, timeout):
        requested_pages.append(params["page"])
        return FakeResponse(params["page"])

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    result = collect_kakao.request_kakao_category(
        "FD6",
        longitude=129.1272,
        latitude=35.1712,
        radius_m=1000,
    )

    assert requested_pages == [1, 2, 3]
    assert len(result) == 45
    assert result.metadata["complete"] is True
    assert result.metadata["request_count"] == 3


def test_search_kakao_nearby_deduplicates_kakao_id_and_keeps_radius(
    monkeypatch,
):
    def fake_request(
        category_group_code,
        *,
        longitude,
        latitude,
        radius_m,
    ):
        if category_group_code != "FD6":
            return []
        return [
            _kakao_item(
                "같은 장소의 먼 결과",
                129.1275,
                35.1715,
                kakao_id="123",
            ),
            _kakao_item(
                "같은 장소의 가까운 결과",
                129.1273,
                35.1713,
                kakao_id="123",
            ),
            _kakao_item(
                "동명이지만 다른 장소",
                129.1274,
                35.1714,
                kakao_id="456",
            ),
            _kakao_item(
                "반경 밖",
                129.2,
                35.2,
                kakao_id="789",
            ),
        ]

    monkeypatch.setattr(collect_kakao, "request_kakao_category", fake_request)

    result = collect_kakao.search_kakao_nearby(FESTIVAL, radius_m=1000)

    assert set(result["place_name"]) == {
        "같은 장소의 가까운 결과",
        "동명이지만 다른 장소",
    }
    assert len(result) == 2
    assert result["distance_m"].max() <= 1000


def test_search_kakao_nearby_returns_all_results_without_internal_cap(
    monkeypatch,
):
    def fake_request(
        category_group_code,
        *,
        longitude,
        latitude,
        radius_m,
    ):
        count = 110 if category_group_code == "FD6" else 1
        return [
            _kakao_item(
                f"{category_group_code} {index}",
                129.1272,
                35.1712,
                kakao_id=f"{category_group_code}-{index}",
            )
            for index in range(count)
        ]

    monkeypatch.setattr(collect_kakao, "request_kakao_category", fake_request)

    result = collect_kakao.search_kakao_nearby(FESTIVAL)

    assert len(result) == 114
    assert set(result["category"]) == {
        "음식",
        "카페",
        "편의점",
        "주차",
        "대중교통",
    }


def test_request_kakao_category_requires_rest_api_key(monkeypatch):
    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "")

    with pytest.raises(ValueError, match="KAKAO_REST_API_KEY"):
        collect_kakao.request_kakao_category(
            "CS2",
            longitude=129.1272,
            latitude=35.1712,
        )


def test_request_kakao_category_splits_when_page_limit_is_not_end(
    monkeypatch,
):
    requested_areas = []

    class FakeResponse:
        def __init__(self, params):
            self.params = params

        def raise_for_status(self):
            return None

        def json(self):
            if self.params["radius"] == 1000:
                return {
                    "documents": [
                        _kakao_item(
                            "루트 일부",
                            129.1272,
                            35.1712,
                            kakao_id="root",
                        )
                    ],
                    "meta": {
                        "total_count": 2,
                        "pageable_count": 2,
                        "is_end": False,
                    },
                }
            return {
                "documents": [],
                "meta": {
                    "total_count": 0,
                    "pageable_count": 0,
                    "is_end": True,
                },
            }

    def fake_get(url, *, headers, params, timeout):
        requested_areas.append((params["radius"], params["page"]))
        return FakeResponse(params)

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao, "KAKAO_MAX_PAGES", 1)
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    result = collect_kakao.request_kakao_category(
        "FD6",
        longitude=129.1272,
        latitude=35.1712,
        radius_m=1000,
    )

    assert requested_areas == [(1000, 1)] + [(500, 1)] * 7
    assert [item["id"] for item in result] == ["root"]
    assert result.metadata["complete"] is True
    assert result.metadata["pagination_incomplete_area_count"] == 1
    assert result.metadata["split_area_count"] == 1


def test_request_kakao_category_rejects_terminal_partial_result(
    monkeypatch,
):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "documents": [
                    _kakao_item(
                        "노출된 한 곳",
                        129.1272,
                        35.1712,
                        kakao_id="one",
                    )
                ],
                "meta": {
                    "total_count": 2,
                    "pageable_count": 1,
                    "is_end": True,
                },
            }

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(collect_kakao, "KAKAO_MAX_SPLIT_DEPTH", 0)
    monkeypatch.setattr(
        collect_kakao.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(),
    )

    with pytest.raises(
        collect_kakao.KakaoIncompleteSearchError,
        match="완전 수집",
    ) as exc_info:
        collect_kakao.request_kakao_category(
            "FD6",
            longitude=129.1272,
            latitude=35.1712,
            radius_m=1000,
        )

    assert exc_info.value.metadata["complete"] is False
    assert exc_info.value.metadata["terminal_incomplete_area_count"] == 1
    assert (
        exc_info.value.metadata["incomplete_reason"]
        == "total_count_exceeds_pageable_count"
    )


def test_request_kakao_category_rejects_missing_pagination_metadata(
    monkeypatch,
):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"documents": [], "meta": {}}

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "rest-api-key")
    monkeypatch.setattr(
        collect_kakao.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(),
    )

    with pytest.raises(
        collect_kakao.KakaoResponseValidationError,
        match="total_count",
    ):
        collect_kakao.request_kakao_category(
            "FD6",
            longitude=129.1272,
            latitude=35.1712,
        )


def test_request_kakao_category_does_not_retry_authentication_failure(
    monkeypatch,
):
    calls = 0

    class FakeResponse:
        status_code = 401

        def raise_for_status(self):
            raise collect_kakao.requests.HTTPError(response=self)

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse()

    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "invalid-key")
    monkeypatch.setattr(collect_kakao.requests, "get", fake_get)

    with pytest.raises(collect_kakao.requests.HTTPError):
        collect_kakao.request_kakao_category(
            "FD6",
            longitude=129.1272,
            latitude=35.1712,
        )

    assert calls == 1


def test_search_kakao_nearby_deduplicates_documents_without_id(
    monkeypatch,
):
    duplicate = _kakao_item("ID 없는 카페", 129.1273, 35.1713)

    def fake_request(
        category_group_code,
        *,
        longitude,
        latitude,
        radius_m,
    ):
        if category_group_code != "CE7":
            return []
        return [duplicate, dict(duplicate)]

    monkeypatch.setattr(collect_kakao, "request_kakao_category", fake_request)

    result = collect_kakao.search_kakao_nearby(FESTIVAL)

    assert result["place_name"].tolist() == ["ID 없는 카페"]
    assert result.attrs["collection_metadata"][
        "cross_category_duplicate_count"
    ] == 1


def test_collect_offline_nearby_places_does_not_overwrite_on_api_failure(
    monkeypatch,
    tmp_path,
):
    master_path = tmp_path / "festival_master.csv"
    pd.DataFrame(
        [
            {
                "festival_id": "festival_one",
                "festival_name": "첫 축제",
                "map_x": 129.1,
                "map_y": 35.1,
            },
            {
                "festival_id": "festival_two",
                "festival_name": "둘째 축제",
                "map_x": 129.2,
                "map_y": 35.2,
            },
        ]
    ).to_csv(master_path, index=False, encoding="utf-8-sig")
    output_dir = tmp_path / "nearby"
    output_dir.mkdir()
    existing = output_dir / "festival_one_nearby_1km.csv"
    existing.write_text("기존 파일\n", encoding="utf-8")
    calls = 0

    def fake_search(festival, *, radius_m):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise collect_kakao.KakaoCollectionError("API 실패")
        frame = pd.DataFrame(
            [
                {
                    **{column: "" for column in collect_kakao.EMPTY_COLUMNS},
                    "place_id": "1",
                    "place_name": "장소",
                    "category": "카페",
                    "category_group_code": "CE7",
                    "distance_m": 10,
                    "map_x": 129.1,
                    "map_y": 35.1,
                    "source": "kakao_local_search",
                }
            ]
        )
        frame.attrs["collection_metadata"] = {
            "complete": True,
            "request_count": 1,
        }
        return frame

    monkeypatch.setattr(collect_kakao, "search_kakao_nearby", fake_search)

    with pytest.raises(collect_kakao.KakaoCollectionError, match="API 실패"):
        collect_kakao.collect_offline_nearby_places(
            festival_master_path=master_path,
            output_dir=output_dir,
        )

    assert existing.read_text(encoding="utf-8") == "기존 파일\n"
    assert list(output_dir.iterdir()) == [existing]


def test_collect_offline_nearby_places_writes_trace_metadata(
    monkeypatch,
    tmp_path,
):
    master_path = tmp_path / "festival_master.csv"
    pd.DataFrame(
        [
            {
                "festival_id": "festival_one",
                "festival_name": "첫 축제",
                "map_x": 129.1,
                "map_y": 35.1,
            }
        ]
    ).to_csv(master_path, index=False, encoding="utf-8-sig")

    def fake_search(festival, *, radius_m):
        frame = pd.DataFrame(
            [
                {
                    "place_id": "1",
                    "place_name": "검증 카페",
                    "category": "카페",
                    "category_group_code": "CE7",
                    "distance_m": 10,
                    "map_x": 129.1,
                    "map_y": 35.1,
                    "address": "부산광역시",
                    "place_url": "https://place.map.kakao.com/1",
                    "source": "kakao_local_search",
                }
            ],
            columns=collect_kakao.EMPTY_COLUMNS,
        )
        frame.attrs["collection_metadata"] = {
            "complete": True,
            "request_count": 3,
            "within_radius_place_count": 1,
        }
        return frame

    monkeypatch.setattr(collect_kakao, "search_kakao_nearby", fake_search)
    output_dir = tmp_path / "nearby"
    saved = collect_kakao.collect_offline_nearby_places(
        festival_master_path=master_path,
        output_dir=output_dir,
        collected_at=datetime(2026, 8, 3, tzinfo=timezone.utc),
    )

    csv_path = output_dir / "festival_one_nearby_1km.csv"
    metadata_path = output_dir / "festival_one_nearby_1km.metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert csv_path.exists()
    assert metadata["complete"] is True
    assert metadata["csv_row_count"] == 1
    assert metadata["csv_sha256"] == saved["festival_one"]["csv_sha256"]
    assert metadata["collected_at"] == "2026-08-03T09:00:00+09:00"


def test_repository_offline_snapshots_are_complete_and_traceable():
    root_dir = Path(__file__).resolve().parents[1]
    nearby_dir = root_dir / "data" / "raw" / "nearby_places"
    festivals = pd.read_csv(
        root_dir / "data" / "raw" / "festival_master.csv",
        encoding="utf-8-sig",
    ).set_index("festival_id")

    for festival_id in (
        "busan_sea_festival",
        "busan_rock_festival",
        "busan_film_festival",
    ):
        csv_path = nearby_dir / f"{festival_id}_nearby_1km.csv"
        metadata_path = (
            nearby_dir / f"{festival_id}_nearby_1km.metadata.json"
        )
        places = pd.read_csv(csv_path, encoding="utf-8-sig")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        assert places.columns.tolist() == collect_kakao.EMPTY_COLUMNS
        assert len(places) >= 100
        assert set(places["category_group_code"]) == set(
            collect_kakao.KAKAO_CATEGORY_GROUPS
        )
        assert places["place_id"].astype(str).is_unique
        assert places["place_url"].str.startswith(
            "http://place.map.kakao.com/"
        ).all()
        assert places["source"].eq("kakao_local_search").all()
        assert places["distance_m"].between(0, 1000).all()

        center = festivals.loc[festival_id]
        recomputed = places.apply(
            lambda row: collect_kakao.haversine_distance_m(
                float(center["map_y"]),
                float(center["map_x"]),
                float(row["map_y"]),
                float(row["map_x"]),
            ),
            axis=1,
        )
        assert (recomputed - places["distance_m"]).abs().max() <= 0.1

        assert metadata["festival_id"] == festival_id
        assert metadata["source"] == "kakao_local_search"
        assert metadata["complete"] is True
        assert metadata["csv_row_count"] == len(places)
        assert metadata["within_radius_place_count"] == len(places)
        assert metadata["csv_sha256"] == collect_kakao._file_sha256(
            csv_path
        )
        assert set(metadata["category_groups"]) == set(
            collect_kakao.KAKAO_CATEGORY_GROUPS
        )
        assert all(
            group["complete"] is True
            and group["terminal_incomplete_area_count"] == 0
            for group in metadata["category_groups"].values()
        )
