import pytest

from src import collect_kakao


FESTIVAL = {
    "festival_id": "busan_film_festival",
    "festival_name": "부산국제영화제",
    "map_x": 129.1272,
    "map_y": 35.1712,
}


def _kakao_item(name, longitude, latitude):
    return {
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


def test_request_kakao_category_requires_rest_api_key(monkeypatch):
    monkeypatch.setattr(collect_kakao, "KAKAO_REST_API_KEY", "")

    with pytest.raises(ValueError, match="KAKAO_REST_API_KEY"):
        collect_kakao.request_kakao_category(
            "CS2",
            longitude=129.1272,
            latitude=35.1712,
        )
