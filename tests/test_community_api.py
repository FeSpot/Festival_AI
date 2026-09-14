import pytest
from fastapi.testclient import TestClient

import src.api as api


@pytest.mark.parametrize(
    ("location", "normalized_location"),
    [
        ("무대", "메인무대"),
        ("공연장", "메인무대"),
        ("메인 스테이지", "메인무대"),
        ("매인 스테이지", "메인무대"),
        ("메인무댜", "메인무대"),
        ("음식 파는 곳", "푸드트럭존"),
        ("메인 게이트", "입구"),
        ("화장실 근처", "화장실"),
        ("차 세우는 곳", "주차장"),
        ("인포메이션", "안내소"),
        ("셔틀 타는 곳", "셔틀버스 탑승장"),
    ],
)
def test_community_analyze_normalizes_festival_location(
    location,
    normalized_location,
):
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={
            "festival_id": "busan_sea_festival",
            "location": location,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["festival_id"] == "busan_sea_festival"
    assert body["original_location"] == location
    assert body["normalized_location"] == normalized_location
    assert body["location_matched"] is True
    assert "confidence" not in body


@pytest.mark.parametrize(
    "location",
    [
        "행사장",
        "바닷가 쪽",
    ],
)
def test_community_analyze_returns_null_when_location_is_ambiguous(location):
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={
            "festival_id": "busan_sea_festival",
            "location": location,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["normalized_location"] is None
    assert body["location_matched"] is False
    assert body["match_method"] == "unmatched"


def test_community_analyze_does_not_load_congestion_model(monkeypatch):
    monkeypatch.setattr(
        api,
        "run_community_prediction",
        lambda text: pytest.fail("통합 API에서 혼잡도 모델을 호출하면 안 됩니다."),
    )

    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={
            "festival_id": "busan_sea_festival",
            "location": "무대",
        },
    )

    assert response.status_code == 200


def test_community_analyze_requires_festival_and_location():
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={},
    )

    assert response.status_code == 422


def test_location_normalize_uses_same_festival_rules():
    response = TestClient(api.app).post(
        "/api/v1/locations/normalize",
        json={
            "festival_id": "busan_sea_festival",
            "location": "food truck",
        },
    )

    assert response.status_code == 200
    assert response.json()["normalized_location"] == "푸드트럭존"
    assert "confidence" not in response.json()


def test_unconfigured_festival_is_not_forced_to_another_festival_location():
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={
            "festival_id": "unknown_festival",
            "location": "무대",
        },
    )

    assert response.status_code == 200
    assert response.json()["normalized_location"] is None
    assert response.json()["match_method"] == "unsupported_festival"
