"""카카오 Local API로 축제장 주변 생활 편의 장소를 조회합니다."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import requests

try:
    from .config import (
        KAKAO_REST_API_KEY,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
    )
except ImportError:
    from config import (
        KAKAO_REST_API_KEY,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
    )


KAKAO_CATEGORY_SEARCH_URL = (
    "https://dapi.kakao.com/v2/local/search/category.json"
)
KAKAO_CATEGORY_GROUPS = {
    "FD6": "음식",
    "CE7": "카페",
    "CS2": "편의점",
    "PK6": "주차",
    "SW8": "대중교통",
}
EMPTY_COLUMNS = [
    "place_name",
    "category",
    "distance_m",
    "map_x",
    "map_y",
    "address",
    "place_url",
    "source",
]


def haversine_distance_m(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    radius_m = 6_371_008.8
    lat1, lat2 = math.radians(latitude1), math.radians(latitude2)
    delta_lat = math.radians(latitude2 - latitude1)
    delta_lon = math.radians(longitude2 - longitude1)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return radius_m * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def request_kakao_category(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int = MAX_NEARBY_DISTANCE_M,
) -> list[dict[str, Any]]:
    if not KAKAO_REST_API_KEY:
        raise ValueError("KAKAO_REST_API_KEY를 .env에 입력하세요.")

    response = requests.get(
        KAKAO_CATEGORY_SEARCH_URL,
        headers={"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"},
        params={
            "category_group_code": category_group_code,
            "x": longitude,
            "y": latitude,
            "radius": min(int(radius_m), 20_000),
            "sort": "distance",
            "size": 15,
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    documents = data.get("documents", [])
    return documents if isinstance(documents, list) else []


def search_kakao_nearby(
    festival: dict[str, Any],
    *,
    radius_m: float = MAX_NEARBY_DISTANCE_M,
) -> pd.DataFrame:
    """카카오 장소를 검색하고 축제장과의 직선거리로 반경을 제한합니다."""
    center_lon = float(festival["map_x"])
    center_lat = float(festival["map_y"])
    rows: list[dict[str, Any]] = []

    for category_group_code, broad_category in KAKAO_CATEGORY_GROUPS.items():
        items = request_kakao_category(
            category_group_code,
            longitude=center_lon,
            latitude=center_lat,
            radius_m=int(radius_m),
        )
        for item in items:
            try:
                longitude = float(item.get("x"))
                latitude = float(item.get("y"))
            except (TypeError, ValueError):
                continue
            distance_m = haversine_distance_m(
                center_lat,
                center_lon,
                latitude,
                longitude,
            )
            if distance_m > radius_m:
                continue
            rows.append(
                {
                    "place_name": str(item.get("place_name") or "주변 장소").strip(),
                    "category": broad_category,
                    "distance_m": round(distance_m, 1),
                    "map_x": longitude,
                    "map_y": latitude,
                    "address": str(
                        item.get("road_address_name")
                        or item.get("address_name")
                        or ""
                    ).strip(),
                    "place_url": str(item.get("place_url") or "").strip(),
                    "source": "kakao_local_search",
                }
            )

    if not rows:
        return pd.DataFrame(columns=EMPTY_COLUMNS)
    result = pd.DataFrame(rows)
    result["_dedupe_name"] = (
        result["place_name"].str.replace(r"\s+", "", regex=True).str.lower()
    )
    result = result.sort_values("distance_m").drop_duplicates("_dedupe_name")
    return result.drop(columns="_dedupe_name").head(MAX_NEARBY_PLACES)
