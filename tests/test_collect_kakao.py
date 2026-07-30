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
            return {"documents": []}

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
                        "pageable_count": 45,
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

    assert len(requested_areas) == 7
    assert requested_areas[0] == (129.1272, 35.1712, 1000, 1)
    assert [area[3] for area in requested_areas[:3]] == [1, 2, 3]
    child_areas = requested_areas[3:]
    assert {area[2] for area in child_areas} == {708}
    assert {area[3] for area in child_areas} == {1}
    assert len({(area[0], area[1]) for area in child_areas}) == 4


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
