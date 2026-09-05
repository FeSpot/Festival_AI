from fastapi.testclient import TestClient

import src.api as api


def _prediction_result() -> api.CommunityPredictResponse:
    return api.CommunityPredictResponse(
        label="매우혼잡",
        label_id=3,
        confidence=0.98,
        probabilities={
            "여유": 0.01,
            "보통": 0.0,
            "혼잡": 0.01,
            "매우혼잡": 0.98,
        },
    )


def test_extract_community_keywords_returns_canonical_terms():
    keywords = api.extract_community_keywords(
        "사람이 너무 많아서 움직이기 힘들고 줄이 길어요"
    )

    assert keywords == ["사람 많음", "이동 어려움", "긴 대기줄"]


def test_community_analyze_accepts_text_only(monkeypatch):
    monkeypatch.setattr(api, "run_community_prediction", lambda text: _prediction_result())
    client = TestClient(api.app)

    response = client.post(
        "/api/v1/community/analyze",
        json={"text": "사람이 너무 많아서 움직이기 힘들어요"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "keywords": ["사람 많음", "이동 어려움"],
        "congestion": {
            "label": "매우혼잡",
            "label_id": 3,
            "confidence": 0.98,
            "probabilities": {
                "여유": 0.01,
                "보통": 0.0,
                "혼잡": 0.01,
                "매우혼잡": 0.98,
            },
        },
    }


def test_community_analyze_rejects_legacy_location_only_payload():
    client = TestClient(api.app)

    response = client.post(
        "/api/v1/community/analyze",
        json={"location": "메인 스테이지"},
    )

    assert response.status_code == 422
