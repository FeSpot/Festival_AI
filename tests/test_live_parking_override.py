import pandas as pd

from src.predict import _nearby_prediction_item, predict_dataframe


class _FixedPipeline:
    def __init__(self, score: float):
        self.score = score

    def predict(self, frame: pd.DataFrame):
        return [self.score] * len(frame)


def _bundle(score: float = 80) -> dict:
    return {
        "pipeline": _FixedPipeline(score),
        "numeric_features": [],
        "categorical_features": [],
    }


def _row(**overrides) -> dict:
    row = {
        "date": "2026-08-07",
        "hour": 19,
        "place_name": "테스트 공영주차장",
        "place_category": "주차",
        "distance_m": 120,
        "live_congestion_score": 20,
        "live_congestion_level": "여유",
        "live_congestion_source": "busan_parking_openapi",
        "live_observed_at": "2026-08-07T19:05:00+09:00",
        "live_is_fresh": True,
        "live_age_seconds": 120,
        "live_confidence": "high",
        "parking_occupied": 20,
        "parking_available": 80,
        "parking_capacity": 100,
    }
    row.update(overrides)
    return row


def test_fresh_live_parking_overrides_model_for_same_hour():
    result = predict_dataframe(pd.DataFrame([_row()]), _bundle())

    assert result.iloc[0]["congestion_score"] == 20
    assert result.iloc[0]["congestion_level"] == "여유"
    assert result.iloc[0]["congestion_measurement_type"] == "observed"
    assert result.iloc[0]["congestion_source"] == "busan_parking_openapi"
    assert result.iloc[0]["congestion_confidence"] == "high"


def test_stale_live_parking_uses_transport_access_proxy():
    result = predict_dataframe(
        pd.DataFrame([_row(live_is_fresh=False)]),
        _bundle(),
    )

    assert result.iloc[0]["congestion_score"] == 80
    assert result.iloc[0]["congestion_level"] == "혼잡"
    assert result.iloc[0]["congestion_measurement_type"] == "proxy"
    assert result.iloc[0]["congestion_source"] == "transport_access_proxy"


def test_live_parking_for_different_hour_uses_transport_access_proxy():
    result = predict_dataframe(
        pd.DataFrame([_row(hour=18)]),
        _bundle(),
    )

    assert result.iloc[0]["congestion_score"] == 80
    assert result.iloc[0]["congestion_level"] == "혼잡"
    assert result.iloc[0]["congestion_measurement_type"] == "proxy"
    assert result.iloc[0]["congestion_source"] == "transport_access_proxy"


def test_nearby_item_exposes_live_parking_capacity_and_source():
    predicted = predict_dataframe(
        pd.DataFrame(
            [
                _row(
                    recommendation_eligible=True,
                    recommendation_eligibility_source="official_public_parking",
                    recommendation_eligibility_basis="공영주차장 확인",
                )
            ]
        ),
        _bundle(),
    ).iloc[0]

    item = _nearby_prediction_item(predicted)

    assert item["measurement_type"] == "observed"
    assert item["source"] == "busan_parking_openapi"
    assert item["confidence"] == "high"
    assert item["observed_at"] == "2026-08-07T19:05:00+09:00"
    assert item["freshness_seconds"] == 120
    assert item["occupied_spaces"] == 20
    assert item["available_spaces"] == 80
    assert item["capacity"] == 100
    assert item["recommendation_eligible"] is True
    assert item["recommendation_eligibility_source"] == (
        "official_public_parking"
    )
    assert item["recommendation_eligibility_basis"] == "공영주차장 확인"
    assert item["metric_id"] == "observed_parking_occupancy"
    assert item["score_semantics"] == "observed_parking_occupancy"
    assert item["observed_occupancy"] == {
        "score": 20.0,
        "level": "여유",
        "source": "busan_parking_openapi",
        "confidence": "high",
        "observed_at": "2026-08-07T19:05:00+09:00",
        "freshness_seconds": 120,
        "occupied_spaces": 20,
        "available_spaces": 80,
        "capacity": 100,
    }


def test_parking_proxy_is_exposed_as_access_not_occupancy():
    predicted = predict_dataframe(
        pd.DataFrame([_row(live_is_fresh=False)]),
        _bundle(),
    ).iloc[0]

    item = _nearby_prediction_item(predicted)

    assert item["metric_id"] == "access_congestion_proxy"
    assert item["score_semantics"] == "access_congestion_proxy"
    assert "observed_occupancy" not in item
    assert item["access_congestion_proxy"]["score"] == 80.0
    assert item["access_congestion_proxy"]["is_parking_occupancy"] is False
