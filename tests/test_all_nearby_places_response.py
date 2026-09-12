import pandas as pd

from src import predict


class _FixedPipeline:
    def predict(self, frame: pd.DataFrame):
        return [50] * len(frame)


def test_prediction_returns_every_collected_place(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: {
            "pipeline": _FixedPipeline(),
            "numeric_features": [],
            "categorical_features": [],
        },
    )
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "start_date": "2026-08-07",
        "end_date": "2026-08-08",
        "start_hour": 18,
        "end_hour": 21,
        "map_x": 128.968,
        "map_y": 35.0464,
        "expected_total_visitors": 80000,
        "main_event_hour": 19,
        "temperature": 29,
        "rain_mm": 0,
    }
    nearby = pd.DataFrame(
        [
            {
                "place_name": f"식당 {index}",
                "category": "음식",
                "distance_m": index + 1,
                "map_x": 128.968,
                "map_y": 35.0464,
            }
            for index in range(25)
        ]
    )
    excluded = [
        ("한내마을 행복센터", "카페"),
        ("부산수영구육아종합지원센터 랑랑키즈카페", "카페"),
        ("삼락동주민센터", "공공시설"),
        ("다대대우아파트", "아파트"),
        ("다대대우아파트 주차장", "주차"),
        ("벡스코 제2전시장 하역장", "주차"),
        ("센텀호텔 웨딩홀", "음식"),
        ("시크릿쥬쥬&또봇 프리미엄키즈카페 부산센텀점", "카페"),
        ("모래성키즈카페", "카페"),
        ("블링워터룸", "카페"),
        ("세라젬 웰라운지 부산센텀직영점", "카페"),
        ("보드랑", "카페"),
        ("햇살가득공방", "음식"),
        ("96길보드차트", "음식"),
    ]
    nearby = pd.concat([nearby, pd.DataFrame([
        {
            "place_name": name,
            "category": category,
            "distance_m": 100,
            "map_x": 128.968,
            "map_y": 35.0464,
        }
        for name, category in excluded
    ])], ignore_index=True)

    result = predict.predict_festival_and_nearby(
        festival,
        nearby,
        include_all_nearby=True,
        target_date="2026-08-07",
        target_hour=19,
    )
    assert len(result["predictions"]) == 1
    slot = result["predictions"][0]
    assert not {name for name, _ in excluded}.intersection(
        item["place_name"] for item in slot["nearby_1km_congestion"]
    )

    assert slot["nearby_1km_summary"]["place_count"] == 25
    assert len(slot["nearby_1km_congestion"]) == 25
    assert (
        len(
            slot["nearby_1km_category_congestion"]["restaurants"]["places"]
        )
        == 25
    )


def test_facility_filter_preserves_named_transit_stops_and_shops():
    items = [
        {"place_name": "삼락동주민센터", "category": "버스정류장"},
        {"place_name": "다대대우아파트", "category": "교통"},
        {"place_name": "CU 사상중흥센터점", "category": "편의점"},
        {"place_name": "장흥회센터", "category": "음식"},
        {"place_name": "아파트상가 카페", "category": "카페"},
    ]
    assert predict._visitor_eligible_nearby_items(items) == items
