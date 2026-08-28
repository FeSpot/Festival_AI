import pandas as pd

from src.predict import build_arrival_recommendations


def _prediction_row(
    date,
    festival_day,
    hour,
    score,
    level="보통",
):
    return {
        "date": date,
        "festival_day": festival_day,
        "hour": hour,
        "time_label": f"{hour:02d}:00~{hour + 1:02d}:00",
        "congestion_score": score,
        "congestion_level": level,
    }


def test_recommends_lowest_congestion_one_to_three_hours_before_main_event():
    predictions = pd.DataFrame(
        [
            _prediction_row("2026-08-07", 1, 15, 10),
            _prediction_row("2026-08-07", 1, 16, 35),
            _prediction_row("2026-08-07", 1, 17, 20, "여유"),
            _prediction_row("2026-08-07", 1, 18, 25),
            _prediction_row("2026-08-07", 1, 19, 90, "매우 혼잡"),
        ]
    )

    recommendations = build_arrival_recommendations(predictions, 19)

    assert recommendations == [
        {
            "date": "2026-08-07",
            "day": "1일차",
            "recommended_arrival_time": "17:00",
            "recommended_arrival_window": "17:00~18:00",
            "main_event_time": "19:00",
            "expected_congestion": {
                "score": 20,
                "level": "여유",
            },
            "reason": "주요 행사 1~3시간 전 시간대 중 예상 혼잡도가 가장 낮습니다.",
        }
    ]


def test_recommends_one_time_per_festival_day():
    predictions = pd.DataFrame(
        [
            _prediction_row("2026-08-07", 1, 16, 30),
            _prediction_row("2026-08-07", 1, 17, 20),
            _prediction_row("2026-08-08", 2, 16, 15),
            _prediction_row("2026-08-08", 2, 17, 25),
        ]
    )

    recommendations = build_arrival_recommendations(predictions, 19)

    assert [item["date"] for item in recommendations] == [
        "2026-08-07",
        "2026-08-08",
    ]
    assert [item["recommended_arrival_time"] for item in recommendations] == [
        "17:00",
        "16:00",
    ]


def test_falls_back_to_main_event_time_when_no_pre_event_slot_exists():
    predictions = pd.DataFrame(
        [_prediction_row("2026-08-07", 1, 19, 55)]
    )

    recommendations = build_arrival_recommendations(predictions, 19)

    assert recommendations[0]["recommended_arrival_time"] == "19:00"
    assert "예측이 없어" in recommendations[0]["reason"]
