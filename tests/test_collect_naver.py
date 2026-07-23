import pytest

from src import collect_naver


FESTIVAL = {
    "festival_id": "busan_film_festival",
    "festival_name": "부산국제영화제",
    "map_x": 129.1272,
    "map_y": 35.1712,
}


def _naver_item(title, longitude, latitude):
    return {
        "title": f"<b>{title}</b>",
        "category": "업종",
        "roadAddress": "부산광역시 해운대구",
        "mapx": str(round(longitude * 10_000_000)),
        "mapy": str(round(latitude * 10_000_000)),
    }


def test_search_naver_nearby_filters_one_kilometer_and_cleans_html(monkeypatch):
    def fake_request(query):
        term = query.rsplit(" ", 1)[-1]
        return [
            _naver_item(f"가까운 {term}", 129.1273, 35.1713),
            _naver_item(f"먼 {term}", 129.2, 35.2),
        ]

    monkeypatch.setattr(collect_naver, "request_naver_local", fake_request)

    result = collect_naver.search_naver_nearby(FESTIVAL)

    assert set(result["place_name"]) == {
        "가까운 음식점",
        "가까운 카페",
        "가까운 편의점",
        "가까운 주차장",
    }
    assert set(result["category"]) == {"음식", "카페", "편의점", "주차"}
    assert result["distance_m"].max() < 1000
    assert not result["place_name"].str.contains("<b>").any()


def test_haversine_distance_is_zero_for_same_point():
    assert collect_naver.haversine_distance_m(35.1, 129.1, 35.1, 129.1) == 0


def test_request_naver_local_sends_client_credentials(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"items": []}

    def fake_get(url, *, headers, params, timeout):
        captured.update(
            url=url,
            headers=headers,
            params=params,
            timeout=timeout,
        )
        return FakeResponse()

    monkeypatch.setattr(collect_naver, "NAVER_API_KEY_ID", "client-id")
    monkeypatch.setattr(collect_naver, "NAVER_API_KEY", "client-secret")
    monkeypatch.setattr(collect_naver.requests, "get", fake_get)

    assert collect_naver.request_naver_local("영화의전당 편의점") == []
    assert captured["headers"] == {
        "X-Naver-Client-Id": "client-id",
        "X-Naver-Client-Secret": "client-secret",
    }
    assert captured["params"]["display"] == 5


@pytest.mark.parametrize(
    "client_id,client_secret",
    [("", "secret"), ("client-id", "")],
)
def test_request_naver_local_requires_both_keys(
    monkeypatch,
    client_id,
    client_secret,
):
    monkeypatch.setattr(collect_naver, "NAVER_API_KEY_ID", client_id)
    monkeypatch.setattr(collect_naver, "NAVER_API_KEY", client_secret)

    with pytest.raises(ValueError, match="NAVER_API_KEY_ID"):
        collect_naver.request_naver_local("영화의전당 편의점")
