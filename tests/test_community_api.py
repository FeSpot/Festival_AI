import pytest
from fastapi.testclient import TestClient

import src.api as api


@pytest.mark.parametrize(
    ("text", "representative_location"),
    [
        ("메인 무대 앞에 사람이 엄청 많아요", "메인 무대"),
        ("매인 스테이지 앞에 사람이 엄청 많아요", "메인 무대"),
        ("메인무댜 앞쪽은 이동하기 힘들어요", "메인 무대"),
        ("푸드트럭 있는 곳 사람 많아요", "푸드트럭존"),
        ("입구 쪽 줄이 엄청 길어요", "입구"),
        ("화장실 근처는 생각보다 한산해요", "화장실"),
    ],
)
def test_community_analyze_extracts_representative_location(
    text,
    representative_location,
):
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={"text": text},
    )

    assert response.status_code == 200
    assert response.json() == {
        "representative_location": representative_location,
        "location_extracted": True,
    }


@pytest.mark.parametrize(
    "text",
    [
        "공연 시작하니까 사람이 갑자기 많아졌어요",
        "여기 지금 사람 진짜 많아요",
    ],
)
def test_community_analyze_returns_null_when_location_is_ambiguous(text):
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={"text": text},
    )

    assert response.status_code == 200
    assert response.json() == {
        "representative_location": None,
        "location_extracted": False,
    }


def test_community_analyze_does_not_load_congestion_model(monkeypatch):
    monkeypatch.setattr(
        api,
        "run_community_prediction",
        lambda text: pytest.fail("통합 API에서 혼잡도 모델을 호출하면 안 됩니다."),
    )

    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={"text": "메인 무대 앞에 사람이 많아요"},
    )

    assert response.status_code == 200


def test_community_analyze_requires_text():
    response = TestClient(api.app).post(
        "/api/v1/community/analyze",
        json={},
    )

    assert response.status_code == 422
