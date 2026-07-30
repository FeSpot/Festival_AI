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
    )
except ImportError:
    from config import (
        KAKAO_REST_API_KEY,
        MAX_NEARBY_DISTANCE_M,
    )


KAKAO_CATEGORY_SEARCH_URL = (
    "https://dapi.kakao.com/v2/local/search/category.json"
)
KAKAO_PAGE_SIZE = 15
KAKAO_MAX_PAGES = 45
KAKAO_MAX_SPLIT_DEPTH = 2
KAKAO_MIN_SPLIT_RADIUS_M = 100
EARTH_RADIUS_M = 6_371_008.8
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
    lat1, lat2 = math.radians(latitude1), math.radians(latitude2)
    delta_lat = math.radians(latitude2 - latitude1)
    delta_lon = math.radians(longitude2 - longitude1)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return EARTH_RADIUS_M * 2 * math.atan2(
        math.sqrt(value),
        math.sqrt(1 - value),
    )


def _request_kakao_category_page(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
    page: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response = requests.get(
        KAKAO_CATEGORY_SEARCH_URL,
        headers={"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"},
        params={
            "category_group_code": category_group_code,
            "x": longitude,
            "y": latitude,
            "radius": radius_m,
            "sort": "distance",
            "page": page,
            "size": KAKAO_PAGE_SIZE,
        },
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    documents = data.get("documents", [])
    meta = data.get("meta", {})
    return (
        documents if isinstance(documents, list) else [],
        meta if isinstance(meta, dict) else {},
    )


def _fetch_kakao_category_pages(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
) -> tuple[list[dict[str, Any]], bool]:
    """한 검색 영역의 페이지와 API 노출 한도 도달 여부를 반환합니다."""
    documents: list[dict[str, Any]] = []
    result_limit_reached = False

    for page in range(1, KAKAO_MAX_PAGES + 1):
        page_documents, meta = _request_kakao_category_page(
            category_group_code,
            longitude=longitude,
            latitude=latitude,
            radius_m=radius_m,
            page=page,
        )
        documents.extend(page_documents)

        total_count = meta.get("total_count")
        pageable_count = meta.get("pageable_count")
        if (
            isinstance(total_count, int)
            and isinstance(pageable_count, int)
            and total_count > pageable_count
        ):
            result_limit_reached = True

        is_end = meta.get("is_end")
        if is_end is True:
            return documents, result_limit_reached
        if not page_documents:
            return documents, result_limit_reached
        if is_end is None and isinstance(pageable_count, int):
            available_pages = max(
                1,
                math.ceil(pageable_count / KAKAO_PAGE_SIZE),
            )
            if page >= available_pages:
                return documents, result_limit_reached
        if is_end is None and len(page_documents) < KAKAO_PAGE_SIZE:
            return documents, result_limit_reached

    return documents, True


def _split_search_areas(
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
) -> list[tuple[float, float, int]]:
    """기존 원을 덮는 네 개의 겹치는 하위 검색 원을 만듭니다."""
    center_offset_m = radius_m / 2
    child_radius_m = max(1, math.ceil(radius_m / math.sqrt(2)))
    latitude_offset = math.degrees(center_offset_m / EARTH_RADIUS_M)
    longitude_scale = max(
        abs(math.cos(math.radians(latitude))),
        1e-12,
    )
    longitude_offset = math.degrees(
        center_offset_m / (EARTH_RADIUS_M * longitude_scale)
    )
    return [
        (
            longitude + longitude_sign * longitude_offset,
            latitude + latitude_sign * latitude_offset,
            child_radius_m,
        )
        for longitude_sign, latitude_sign in (
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        )
    ]


def _request_kakao_category_area(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
    split_depth: int,
) -> list[dict[str, Any]]:
    documents, result_limit_reached = _fetch_kakao_category_pages(
        category_group_code,
        longitude=longitude,
        latitude=latitude,
        radius_m=radius_m,
    )
    if (
        not result_limit_reached
        or split_depth >= KAKAO_MAX_SPLIT_DEPTH
        or radius_m <= KAKAO_MIN_SPLIT_RADIUS_M
    ):
        return documents

    for child_longitude, child_latitude, child_radius_m in _split_search_areas(
        longitude=longitude,
        latitude=latitude,
        radius_m=radius_m,
    ):
        documents.extend(
            _request_kakao_category_area(
                category_group_code,
                longitude=child_longitude,
                latitude=child_latitude,
                radius_m=child_radius_m,
                split_depth=split_depth + 1,
            )
        )
    return documents


def request_kakao_category(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int = MAX_NEARBY_DISTANCE_M,
) -> list[dict[str, Any]]:
    if not KAKAO_REST_API_KEY:
        raise ValueError("KAKAO_REST_API_KEY를 .env에 입력하세요.")
    search_radius_m = max(1, min(int(radius_m), 20_000))
    return _request_kakao_category_area(
        category_group_code,
        longitude=longitude,
        latitude=latitude,
        radius_m=search_radius_m,
        split_depth=0,
    )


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
                    "_kakao_id": str(item.get("id") or "").strip(),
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
    result = pd.DataFrame(rows).sort_values("distance_m", kind="stable")
    has_kakao_id = result["_kakao_id"].ne("")
    result = pd.concat(
        [
            result.loc[has_kakao_id].drop_duplicates("_kakao_id"),
            result.loc[~has_kakao_id],
        ],
        ignore_index=True,
    ).sort_values("distance_m", kind="stable")
    return result.drop(columns="_kakao_id").reset_index(drop=True)
