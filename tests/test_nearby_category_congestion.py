from src.predict import (
    build_nearby_category_congestion,
    build_nearby_congestion_summary,
)


def _place(name, category, score, level="보통"):
    item = {
        "place_name": name,
        "category": category,
        "distance_m": 100,
        "score": score,
        "level": level,
        "longitude": 129.1,
        "latitude": 35.1,
    }
    if any(alias in category.lower() for alias in ("주차", "parking", "pk6")):
        item["recommendation_eligible"] = True
    return item


def test_parking_congestion_excludes_places_unavailable_to_festival_visitors():
    public = _place("관람객 이용 주차장", "주차", 40)
    private = _place("아파트 전용 주차장", "주차", 100)
    private["recommendation_eligible"] = False

    category = build_nearby_category_congestion(
        [public, private],
        place_limit=None,
    )["parking_lots"]
    summary = build_nearby_congestion_summary([public, private])

    assert category["place_count"] == 1
    assert category["average_score"] == 40.0
    assert [place["place_name"] for place in category["places"]] == [
        "관람객 이용 주차장"
    ]
    assert summary["place_count"] == 1
    assert summary["signals"][0]["place_count"] == 1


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


def test_nearby_summary_balances_independent_category_signals():
    items = [
        _place("식당", "음식", 20, "여유"),
        _place("카페", "카페", 40),
        _place("주차장", "주차", 60),
        _place("관광지", "관광", None, "정보 없음"),
    ]

    result = build_nearby_congestion_summary(items)

    assert result["radius_m"] == 1000
    assert result["place_count"] == 4
    assert result["scored_place_count"] == 3
    assert result["unscored_place_count"] == 1
    assert result["metric_name"] == "예상 상대 혼잡지수"
    assert result["expected_relative_congestion_index"] == 45.0
    assert result["average_score"] == 45.0
    assert result["level"] == "보통"
    assert result["status"] == "available"
    assert result["confidence"] == "low"
    assert result["meets_minimum_signal_requirement"] is True
    assert result["aggregation_method"] == (
        "equal_weighted_independent_signals"
    )
    assert result["signal_count"] == 2
    assert result["composite_signal_count"] == 2
    assert result["signal_coverage"] == {
        "available_signal_count": 2,
        "possible_signal_count": 3,
        "coverage_ratio": 0.667,
        "available_signal_ids": [
            "food_cafe_area_activity",
            "transport_access",
        ],
        "missing_signal_ids": ["parking_occupancy"],
    }
    assert [
        (signal["signal_id"], signal["average_score"])
        for signal in result["signals"]
    ] == [
        ("food_cafe_area_activity", 30.0),
        ("transport_access", 60.0),
    ]


def test_nearby_summary_returns_information_missing_when_empty():
    result = build_nearby_congestion_summary([])

    assert result["radius_m"] == 1000
    assert result["place_count"] == 0
    assert result["scored_place_count"] == 0
    assert result["unscored_place_count"] == 0
    assert result["average_score"] is None
    assert result["level"] == "정보 없음"
    assert result["signal_count"] == 0
    assert result["composite_signal_count"] == 0
    assert result["signal_coverage"]["available_signal_count"] == 0
    assert result["signal_coverage"]["possible_signal_count"] == 3
    assert result["signals"] == []


def test_nearby_summary_is_not_weighted_by_repeated_food_places():
    few_food = [
        _place("식당", "음식", 40),
        _place("역", "대중교통", 60),
        _place("주차장", "주차", 80),
    ]
    many_food = [
        *[_place(f"식당 {index}", "음식", 40) for index in range(100)],
        _place("역", "대중교통", 60),
        _place("주차장", "주차", 80),
    ]

    assert build_nearby_congestion_summary(few_food)["average_score"] == 55.0
    assert build_nearby_congestion_summary(many_food)["average_score"] == 55.0


def test_nearby_summary_separates_observed_parking_from_transport_proxy():
    observed = _place("실측 주차장", "주차", 70)
    observed["measurement_type"] = "observed"
    observed["occupied_spaces"] = 70
    observed["capacity"] = 100
    proxy = _place("추정 주차장", "주차", 20)
    proxy["measurement_type"] = "proxy"
    proxy["source"] = "transport_access_proxy"

    result = build_nearby_congestion_summary([observed, proxy])

    assert result["average_score"] == 45.0
    assert [
        signal["signal_id"] for signal in result["signals"]
    ] == ["transport_access", "parking_occupancy"]
    occupancy = result["signals"][1]
    assert occupancy["selection"] == "capacity_weighted_occupancy"
    assert occupancy["occupied_spaces"] == 70
    assert occupancy["capacity"] == 100


def test_parking_occupancy_uses_total_occupied_over_total_capacity():
    small_busy = _place("작은 주차장", "주차", 90)
    small_busy.update(
        {
            "measurement_type": "observed",
            "occupied_spaces": 90,
            "capacity": 100,
        }
    )
    large_empty = _place("큰 주차장", "주차", 1.1)
    large_empty.update(
        {
            "measurement_type": "observed",
            "occupied_spaces": 10,
            "capacity": 900,
        }
    )

    result = build_nearby_congestion_summary([small_busy, large_empty])

    assert result["metric_name"] == "예상 상대 혼잡지수"
    assert result["expected_relative_congestion_index"] is None
    assert result["average_score"] is None
    assert result["status"] == "insufficient_signals"
    assert result["meets_minimum_signal_requirement"] is False
    occupancy = result["signals"][0]
    assert occupancy["average_score"] == 10.0
    assert occupancy["occupied_spaces"] == 100
    assert occupancy["capacity"] == 1000


def test_nearby_relative_index_requires_two_confident_signals():
    food = _place("식당", "음식", 40)
    food["confidence"] = "none"
    transport = _place("역", "교통", 60)
    transport["confidence"] = "none"

    result = build_nearby_congestion_summary([food, transport])

    assert result["expected_relative_congestion_index"] is None
    assert result["status"] == "insufficient_confidence"
    assert result["minimum_required_signal_count"] == 2
    assert result["minimum_required_signal_confidence"] == "low"
    assert result["meets_minimum_confidence_requirement"] is False


def test_parking_category_never_averages_observation_with_access_proxy():
    observed = _place("실측 주차장", "주차", 80)
    observed.update(
        {
            "measurement_type": "observed",
            "occupied_spaces": 80,
            "capacity": 100,
            "source": "parking_openapi",
            "confidence": "high",
        }
    )
    proxy = _place("추정 주차장", "주차", 20)
    proxy.update(
        {
            "measurement_type": "proxy",
            "source": "transport_access_proxy",
            "confidence": "low",
        }
    )

    parking = build_nearby_category_congestion(
        [observed, proxy],
        place_limit=None,
    )["parking_lots"]

    assert parking["average_score"] == 80.0
    assert parking["score_semantics"] == "observed_parking_occupancy"
    breakdown = parking["score_breakdown"]
    assert breakdown["observed_occupancy"]["average_score"] == 80.0
    assert breakdown["observed_occupancy"]["place_count"] == 1
    assert breakdown["access_congestion_proxy"]["average_score"] == 20.0
    assert breakdown["access_congestion_proxy"]["place_count"] == 1


def test_category_response_returns_all_matching_places():
    items = [
        _place(f"식당 {index}", "음식", index)
        for index in range(25)
    ]

    result = build_nearby_category_congestion(items, place_limit=None)

    assert result["restaurants"]["place_count"] == 25
    assert len(result["restaurants"]["places"]) == 25
