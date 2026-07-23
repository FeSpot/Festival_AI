"""네이버 지역검색 API로 축제장 주변 생활 편의 장소를 조회합니다."""

from __future__ import annotations

from html import unescape
import math
import re
from typing import Any

import pandas as pd
import requests

try:
    from .config import (
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        NAVER_API_KEY,
        NAVER_API_KEY_ID,
    )
except ImportError:
    from config import (
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        NAVER_API_KEY,
        NAVER_API_KEY_ID,
    )


NAVER_LOCAL_SEARCH_URL = "https://openapi.naver.com/v1/search/local.json"
NAVER_SEARCH_ANCHORS = {
    "busan_sea_festival": "다대포해수욕장",
    "busan_rock_festival": "삼락생태공원",
    "busan_film_festival": "영화의전당",
}
NAVER_SEARCH_CATEGORIES = {
    "음식점": "음식",
    "카페": "카페",
    "편의점": "편의점",
    "주차장": "주차",
}
EMPTY_COLUMNS = [
    "place_name",
    "category",
    "distance_m",
    "map_x",
    "map_y",
    "address",
    "source",
]


def _clean_text(value: Any) -> str:
    return unescape(re.sub(r"<[^>]+>", "", str(value or ""))).strip()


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


def _parse_naver_coordinate(value: Any) -> float:
    coordinate = float(value)
    if abs(coordinate) > 1_000:
        coordinate /= 10_000_000
    return coordinate


def request_naver_local(query: str) -> list[dict[str, Any]]:
    if not NAVER_API_KEY_ID or not NAVER_API_KEY:
        raise ValueError("NAVER_API_KEY_ID와 NAVER_API_KEY를 .env에 입력하세요.")

    response = requests.get(
        NAVER_LOCAL_SEARCH_URL,
        headers={
            "X-Naver-Client-Id": NAVER_API_KEY_ID,
            "X-Naver-Client-Secret": NAVER_API_KEY,
        },
        params={
            "query": query,
            "display": 5,
            "start": 1,
            "sort": "comment",
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    items = data.get("items", [])
    return items if isinstance(items, list) else []


def search_naver_nearby(
    festival: dict[str, Any],
    *,
    radius_m: float = MAX_NEARBY_DISTANCE_M,
) -> pd.DataFrame:
    """생활 편의 장소를 검색하고 축제장과의 직선거리로 반경을 제한합니다."""
    festival_id = str(festival["festival_id"])
    anchor = NAVER_SEARCH_ANCHORS.get(
        festival_id,
        str(festival.get("festival_name", "")),
    )
    center_lon = float(festival["map_x"])
    center_lat = float(festival["map_y"])
    rows: list[dict[str, Any]] = []

    for search_term, broad_category in NAVER_SEARCH_CATEGORIES.items():
        for item in request_naver_local(f"부산 {anchor} {search_term}"):
            try:
                longitude = _parse_naver_coordinate(item.get("mapx"))
                latitude = _parse_naver_coordinate(item.get("mapy"))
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
                    "place_name": _clean_text(item.get("title")) or "주변 장소",
                    "category": broad_category,
                    "distance_m": round(distance_m, 1),
                    "map_x": longitude,
                    "map_y": latitude,
                    "address": _clean_text(
                        item.get("roadAddress") or item.get("address")
                    ),
                    "source": "naver_local_search",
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
