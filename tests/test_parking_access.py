import pandas as pd

from src.parking_access import apply_verified_visitor_parking_access


def _parking(name: str, place_id: str) -> dict:
    return {
        "place_name": name,
        "category": "주차",
        "distance_m": 100,
        "place_url": f"http://place.map.kakao.com/{place_id}",
    }


def test_sea_festival_inventory_allows_only_verified_visitor_parking():
    nearby = pd.DataFrame(
        [
            _parking("중앙 공영주차장", "1607319405"),
            _parking("다대대우아파트 주차장", "20575666"),
            _parking("확인되지 않은 노상공영주차장", "1364627054"),
            {
                "place_name": "일반 음식점",
                "category": "음식점",
                "distance_m": 200,
            },
        ]
    )

    result = apply_verified_visitor_parking_access(
        nearby,
        "busan_sea_festival",
    )
    parking = result[result["category"] == "주차"].set_index("place_name")

    assert bool(parking.loc["중앙 공영주차장", "recommendation_eligible"])
    assert not bool(
        parking.loc["다대대우아파트 주차장", "recommendation_eligible"]
    )
    assert not bool(
        parking.loc[
            "확인되지 않은 노상공영주차장",
            "recommendation_eligible",
        ]
    )
    assert (
        parking.loc[
            "중앙 공영주차장",
            "recommendation_eligibility_basis",
        ]
        == "general_visitor_access_verified"
    )
    assert pd.isna(result.iloc[3]["recommendation_eligible"])


def test_film_inventory_deduplicates_to_verified_logical_facilities():
    nearby = pd.DataFrame(
        [
            _parking("벡스코 주차장6", "17932890"),
            _parking("벡스코 주차장", "1261658411"),
            _parking("수영팔도시장 공영주차장", "27532534"),
        ]
    )

    result = apply_verified_visitor_parking_access(
        nearby,
        "busan_film_festival",
    )

    assert result["recommendation_eligible"].tolist() == [True, False, False]
    assert result.iloc[0]["canonical_parking_name"] == (
        "BEXCO 제1전시장 일반주차장"
    )
