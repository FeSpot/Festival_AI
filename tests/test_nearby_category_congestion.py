from src.predict import (
    build_nearby_category_congestion,
    build_nearby_congestion_summary,
)


def _place(name, category, score, level="보통"):
    return {
        "place_name": name,
        "category": category,
        "distance_m": 100,
        "score": score,
        "level": level,
        "longitude": 129.1,
        "latitude": 35.1,
    }


def test_groups_restaurants_cafes_and_parking_lots():
    items = [
        _place("식당 A", "음식", 70, "혼잡"),
        _place("식당 B", "음식점", 50),
        _place("카페 A", "카페", 40),
        _place("주차장 A", "주차", 80, "혼잡"),
        _place("편의점 A", "편의점", 30),
    ]

    result = build_nearby_category_congestion(items, place_limit=None)

    assert result["restaurants"]["category"] == "음식점"
    assert result["restaurants"]["place_count"] == 2
    assert result["restaurants"]["average_score"] == 60.0
    assert result["restaurants"]["level"] == "보통"
    assert [place["place_name"] for place in result["restaurants"]["places"]] == [
        "식당 A",
        "식당 B",
    ]
    assert result["cafes"]["average_score"] == 40.0
    assert result["parking_lots"]["average_score"] == 80.0


def test_returns_information_unavailable_for_empty_category():
    result = build_nearby_category_congestion([])

    assert result["restaurants"] == {
        "category": "음식점",
        "place_count": 0,
        "average_score": None,
        "level": "정보 없음",
        "places": [],
    }
    assert result["cafes"]["level"] == "정보 없음"
    assert result["parking_lots"]["level"] == "정보 없음"


def test_accepts_kakao_category_codes_and_english_aliases():
    items = [
        _place("식당", "FD6", 45),
        _place("카페", "Cafe", 35),
        _place("주차장", "parking", 55),
    ]

    result = build_nearby_category_congestion(items)

    assert result["restaurants"]["place_count"] == 1
    assert result["cafes"]["place_count"] == 1
    assert result["parking_lots"]["place_count"] == 1


def test_nearby_summary_uses_all_places():
    items = [
        _place("식당", "음식", 20, "여유"),
        _place("카페", "카페", 40),
        _place("주차장", "주차", 60),
        _place("관광지", "관광", 80, "혼잡"),
    ]

    result = build_nearby_congestion_summary(items)

    assert result == {
        "radius_m": 1000,
        "place_count": 4,
        "average_score": 50.0,
        "level": "보통",
    }


def test_nearby_summary_returns_information_missing_when_empty():
    assert build_nearby_congestion_summary([]) == {
        "radius_m": 1000,
        "place_count": 0,
        "average_score": None,
        "level": "정보 없음",
    }


def test_category_response_returns_all_matching_places():
    items = [
        _place(f"식당 {index}", "음식", index)
        for index in range(25)
    ]

    result = build_nearby_category_congestion(items, place_limit=None)

    assert result["restaurants"]["place_count"] == 25
    assert len(result["restaurants"]["places"]) == 25
