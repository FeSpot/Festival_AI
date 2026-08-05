"""카카오 Local API로 축제장 주변 생활 편의 장소를 완전 수집합니다.

카카오 카테고리 검색은 한 검색 영역에서 최대 45개 문서만 노출합니다.
따라서 밀집 영역은 더 작은 겹침 원으로 재귀 분할하고, 모든 최종 영역의
페이지가 완결됐을 때만 결과를 반환합니다. 부분 수집은 정상 결과나 오프라인
CSV로 저장하지 않습니다.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable
import unicodedata

import pandas as pd
import requests

try:
    from .config import (
        KAKAO_REST_API_KEY,
        MAX_NEARBY_DISTANCE_M,
        RAW_DIR,
    )
except ImportError:
    from config import (
        KAKAO_REST_API_KEY,
        MAX_NEARBY_DISTANCE_M,
        RAW_DIR,
    )


KAKAO_CATEGORY_SEARCH_URL = (
    "https://dapi.kakao.com/v2/local/search/category.json"
)
KAKAO_LOCAL_API_DOC_URL = (
    "https://developers.kakao.com/docs/ko/local/dev-guide"
    "#search-by-category"
)
KAKAO_PAGE_SIZE = 15
KAKAO_MAX_PAGES = 45
KAKAO_PAGEABLE_LIMIT = 45
KAKAO_MAX_SPLIT_DEPTH = 10
KAKAO_MIN_SPLIT_RADIUS_M = 2
KAKAO_REQUEST_RETRIES = 3
KAKAO_RETRY_BACKOFF_SECONDS = 0.2
KAKAO_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
EARTH_RADIUS_M = 6_371_008.8
KST = timezone(timedelta(hours=9), name="KST")
KAKAO_CATEGORY_GROUPS = {
    "FD6": "음식",
    "CE7": "카페",
    "CS2": "편의점",
    "PK6": "주차",
    "SW8": "대중교통",
}
EMPTY_COLUMNS = [
    "place_id",
    "place_name",
    "category",
    "category_group_code",
    "distance_m",
    "map_x",
    "map_y",
    "address",
    "place_url",
    "source",
]
DEFAULT_FESTIVAL_MASTER_PATH = RAW_DIR / "festival_master.csv"
DEFAULT_OUTPUT_DIR = RAW_DIR / "nearby_places"


class KakaoCollectionError(RuntimeError):
    """카카오 응답을 완전한 장소 결과로 사용할 수 없을 때 발생합니다."""


class KakaoResponseValidationError(KakaoCollectionError):
    """카카오 응답 구조나 페이지 메타데이터가 유효하지 않습니다."""


class KakaoIncompleteSearchError(KakaoCollectionError):
    """공간 분할 후에도 한 영역의 검색 노출 한도가 해소되지 않았습니다."""

    def __init__(self, message: str, *, metadata: dict[str, Any]):
        super().__init__(message)
        self.metadata = metadata


class KakaoDocuments(list[dict[str, Any]]):
    """기존 list 인터페이스를 유지하면서 수집 메타데이터를 전달합니다."""

    def __init__(
        self,
        documents: Iterable[dict[str, Any]] = (),
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(documents)
        self.metadata = dict(metadata or {})


@dataclass
class KakaoCollectionStats:
    category_group_code: str
    request_count: int = 0
    searched_area_count: int = 0
    completed_leaf_area_count: int = 0
    split_area_count: int = 0
    saturated_area_count: int = 0
    pagination_incomplete_area_count: int = 0
    terminal_incomplete_area_count: int = 0
    raw_document_count: int = 0
    duplicate_document_count: int = 0
    max_split_depth_reached: int = 0

    def to_metadata(
        self,
        *,
        complete: bool,
        place_count: int,
    ) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            {
                "complete": complete,
                "place_count": place_count,
            }
        )
        return result


@dataclass(frozen=True)
class KakaoAreaPageResult:
    documents: list[dict[str, Any]]
    requires_split: bool
    incomplete_reason: str | None
    total_count: int
    pageable_count: int


def _positive_finite_radius(radius_m: float) -> float:
    if isinstance(radius_m, bool):
        raise ValueError("radius_m must be a positive finite number")
    try:
        normalized = float(radius_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "radius_m must be a positive finite number"
        ) from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError("radius_m must be a positive finite number")
    return normalized


def _valid_coordinate(
    value: object,
    *,
    minimum: float,
    maximum: float,
    name: str,
) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite WGS84 coordinate") from exc
    if not math.isfinite(normalized) or not minimum <= normalized <= maximum:
        raise ValueError(f"{name} must be a finite WGS84 coordinate")
    return normalized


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
    value = min(1.0, max(0.0, value))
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
    response = None
    for attempt in range(KAKAO_REQUEST_RETRIES):
        try:
            response = requests.get(
                KAKAO_CATEGORY_SEARCH_URL,
                headers={
                    "Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"
                },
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
            status_code = getattr(response, "status_code", None)
            if (
                status_code in KAKAO_RETRYABLE_STATUS_CODES
                and attempt + 1 < KAKAO_REQUEST_RETRIES
            ):
                time.sleep(KAKAO_RETRY_BACKOFF_SECONDS * (2**attempt))
                continue
            response.raise_for_status()
            break
        except requests.HTTPError:
            # 인증/파라미터 오류처럼 재시도로 바뀌지 않는 HTTP 실패는
            # 즉시 노출합니다. 429와 5xx는 위 상태 코드 분기에서만 재시도합니다.
            raise
        except requests.RequestException:
            if attempt + 1 >= KAKAO_REQUEST_RETRIES:
                raise
            time.sleep(KAKAO_RETRY_BACKOFF_SECONDS * (2**attempt))

    if response is None:  # pragma: no cover - loop always assigns or raises
        raise KakaoCollectionError("카카오 Local API 응답을 받지 못했습니다.")
    try:
        data = response.json()
    except (TypeError, ValueError) as exc:
        raise KakaoResponseValidationError(
            "카카오 Local API가 유효한 JSON을 반환하지 않았습니다."
        ) from exc
    if not isinstance(data, dict):
        raise KakaoResponseValidationError(
            "카카오 Local API 응답 본문은 JSON 객체여야 합니다."
        )
    documents = data.get("documents")
    meta = data.get("meta")
    if not isinstance(documents, list):
        raise KakaoResponseValidationError(
            "카카오 Local API 응답 documents가 배열이 아닙니다."
        )
    if not all(isinstance(document, dict) for document in documents):
        raise KakaoResponseValidationError(
            "카카오 Local API documents에 객체가 아닌 값이 있습니다."
        )
    if not isinstance(meta, dict):
        raise KakaoResponseValidationError(
            "카카오 Local API 응답 meta가 객체가 아닙니다."
        )
    return documents, meta


def _meta_count(meta: dict[str, Any], key: str) -> int:
    value = meta.get(key)
    if type(value) is not int or value < 0:
        raise KakaoResponseValidationError(
            f"카카오 Local API meta.{key}가 0 이상의 정수가 아닙니다."
        )
    return value


def _validate_page_meta(
    meta: dict[str, Any],
    documents: list[dict[str, Any]],
) -> tuple[int, int, bool]:
    total_count = _meta_count(meta, "total_count")
    pageable_count = _meta_count(meta, "pageable_count")
    is_end = meta.get("is_end")
    if type(is_end) is not bool:
        raise KakaoResponseValidationError(
            "카카오 Local API meta.is_end가 boolean이 아닙니다."
        )
    if pageable_count > total_count:
        raise KakaoResponseValidationError(
            "카카오 Local API pageable_count가 total_count보다 큽니다."
        )
    if pageable_count > KAKAO_PAGEABLE_LIMIT:
        raise KakaoResponseValidationError(
            "카카오 Local API pageable_count가 공식 노출 한도를 넘었습니다."
        )
    if len(documents) > KAKAO_PAGE_SIZE:
        raise KakaoResponseValidationError(
            "카카오 Local API 한 페이지 문서 수가 요청 크기를 넘었습니다."
        )
    return total_count, pageable_count, is_end


def _fetch_kakao_category_pages(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
    stats: KakaoCollectionStats | None = None,
) -> KakaoAreaPageResult:
    """한 영역의 페이지를 읽고 공간 재분할 필요 여부를 반환합니다."""
    documents: list[dict[str, Any]] = []
    expected_counts: tuple[int, int] | None = None

    for page in range(1, KAKAO_MAX_PAGES + 1):
        if stats is not None:
            stats.request_count += 1
        page_documents, meta = _request_kakao_category_page(
            category_group_code,
            longitude=longitude,
            latitude=latitude,
            radius_m=radius_m,
            page=page,
        )
        total_count, pageable_count, is_end = _validate_page_meta(
            meta,
            page_documents,
        )
        current_counts = (total_count, pageable_count)
        if expected_counts is None:
            expected_counts = current_counts
        elif current_counts != expected_counts:
            raise KakaoResponseValidationError(
                "카카오 Local API 페이지 사이에서 total_count 또는 "
                "pageable_count가 변경되었습니다."
            )

        documents.extend(page_documents)
        if stats is not None:
            stats.raw_document_count += len(page_documents)
        if len(documents) > pageable_count:
            raise KakaoResponseValidationError(
                "카카오 Local API가 pageable_count보다 많은 문서를 "
                "반환했습니다."
            )

        if is_end:
            if len(documents) != pageable_count:
                raise KakaoResponseValidationError(
                    "카카오 Local API가 마지막 페이지까지 반환한 문서 수와 "
                    "pageable_count가 일치하지 않습니다."
                )
            saturated = total_count > pageable_count
            return KakaoAreaPageResult(
                documents=documents,
                requires_split=saturated,
                incomplete_reason=(
                    "total_count_exceeds_pageable_count"
                    if saturated
                    else None
                ),
                total_count=total_count,
                pageable_count=pageable_count,
            )

        if not page_documents:
            return KakaoAreaPageResult(
                documents=documents,
                requires_split=True,
                incomplete_reason="empty_page_before_is_end",
                total_count=total_count,
                pageable_count=pageable_count,
            )

    if expected_counts is None:  # pragma: no cover - page range is non-empty
        raise KakaoResponseValidationError(
            "카카오 Local API 페이지를 조회하지 못했습니다."
        )
    return KakaoAreaPageResult(
        documents=documents,
        requires_split=True,
        incomplete_reason="max_page_reached_before_is_end",
        total_count=expected_counts[0],
        pageable_count=expected_counts[1],
    )


def _split_search_areas(
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
) -> list[tuple[float, float, int]]:
    """기존 원을 덮되 중심 중복을 줄인 일곱 개의 하위 원을 만듭니다.

    반지름이 절반인 중심 원 하나와, 중심에서 ``sqrt(3) / 2 * r``만큼
    떨어진 육각 배치 여섯 원을 사용합니다. 외곽 원 사이의 원주 경계와
    원래 원의 경계가 만나므로 전체 검색 원을 덮고, 밀집 중심점이 네 개
    자식에 동시에 복제되던 정사각 분할보다 API 호출 증가를 억제합니다.
    """
    child_radius_m = max(1, math.ceil(radius_m / 2))
    center_offset_m = math.sqrt(3) * radius_m / 2
    latitude_scale = math.degrees(1 / EARTH_RADIUS_M)
    longitude_scale = max(
        abs(math.cos(math.radians(latitude))),
        1e-12,
    )
    areas = [(longitude, latitude, child_radius_m)]
    for angle_degrees in range(0, 360, 60):
        angle = math.radians(angle_degrees)
        east_m = center_offset_m * math.cos(angle)
        north_m = center_offset_m * math.sin(angle)
        areas.append(
            (
                longitude
                + east_m * latitude_scale / longitude_scale,
                latitude + north_m * latitude_scale,
                child_radius_m,
            )
        )
    return areas


def _request_kakao_category_area(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
    split_depth: int,
    stats: KakaoCollectionStats | None = None,
) -> list[dict[str, Any]]:
    if stats is None:
        stats = KakaoCollectionStats(category_group_code)
    stats.searched_area_count += 1
    stats.max_split_depth_reached = max(
        stats.max_split_depth_reached,
        split_depth,
    )
    area = _fetch_kakao_category_pages(
        category_group_code,
        longitude=longitude,
        latitude=latitude,
        radius_m=radius_m,
        stats=stats,
    )
    if not area.requires_split:
        stats.completed_leaf_area_count += 1
        return area.documents

    if area.incomplete_reason == "total_count_exceeds_pageable_count":
        stats.saturated_area_count += 1
    else:
        stats.pagination_incomplete_area_count += 1

    if (
        split_depth >= KAKAO_MAX_SPLIT_DEPTH
        or radius_m <= KAKAO_MIN_SPLIT_RADIUS_M
    ):
        stats.terminal_incomplete_area_count += 1
        metadata = stats.to_metadata(
            complete=False,
            place_count=len(area.documents),
        )
        metadata.update(
            {
                "incomplete_reason": area.incomplete_reason,
                "incomplete_area": {
                    "longitude": longitude,
                    "latitude": latitude,
                    "radius_m": radius_m,
                    "split_depth": split_depth,
                    "total_count": area.total_count,
                    "pageable_count": area.pageable_count,
                },
            }
        )
        raise KakaoIncompleteSearchError(
            "카카오 장소 검색 영역을 더 분할할 수 없어 완전 수집에 "
            f"실패했습니다: category={category_group_code}, "
            f"radius={radius_m}m, depth={split_depth}, "
            f"reason={area.incomplete_reason}",
            metadata=metadata,
        )

    stats.split_area_count += 1
    documents = list(area.documents)
    for child_longitude, child_latitude, child_radius_m in (
        _split_search_areas(
            longitude=longitude,
            latitude=latitude,
            radius_m=radius_m,
        )
    ):
        documents.extend(
            _request_kakao_category_area(
                category_group_code,
                longitude=child_longitude,
                latitude=child_latitude,
                radius_m=child_radius_m,
                split_depth=split_depth + 1,
                stats=stats,
            )
        )
    return documents


def _normalized_identity_text(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return "".join(normalized.split()).casefold()


def _document_identity(document: dict[str, Any]) -> tuple[object, ...]:
    place_id = str(document.get("id") or "").strip()
    if place_id:
        return ("id", place_id)
    try:
        longitude = round(float(document.get("x")), 7)
        latitude = round(float(document.get("y")), 7)
    except (TypeError, ValueError):
        longitude = str(document.get("x") or "").strip()
        latitude = str(document.get("y") or "").strip()
    return (
        "fallback",
        _normalized_identity_text(document.get("place_name")),
        longitude,
        latitude,
        _normalized_identity_text(
            document.get("road_address_name")
            or document.get("address_name")
        ),
    )


def _deduplicate_documents(
    documents: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[object, ...]] = set()
    duplicate_count = 0
    for document in documents:
        identity = _document_identity(document)
        if identity in seen:
            duplicate_count += 1
            continue
        seen.add(identity)
        unique.append(document)
    return unique, duplicate_count


def request_kakao_category(
    category_group_code: str,
    *,
    longitude: float,
    latitude: float,
    radius_m: int = MAX_NEARBY_DISTANCE_M,
) -> KakaoDocuments:
    if not KAKAO_REST_API_KEY:
        raise ValueError("KAKAO_REST_API_KEY를 .env에 입력하세요.")
    normalized_code = str(category_group_code).strip().upper()
    if normalized_code not in KAKAO_CATEGORY_GROUPS:
        supported = ", ".join(KAKAO_CATEGORY_GROUPS)
        raise ValueError(
            f"지원하지 않는 카카오 카테고리 코드입니다: "
            f"{category_group_code}. 지원 코드: {supported}"
        )
    center_longitude = _valid_coordinate(
        longitude,
        minimum=-180,
        maximum=180,
        name="longitude",
    )
    center_latitude = _valid_coordinate(
        latitude,
        minimum=-90,
        maximum=90,
        name="latitude",
    )
    search_radius_m = max(
        1,
        min(math.ceil(_positive_finite_radius(radius_m)), 20_000),
    )
    stats = KakaoCollectionStats(normalized_code)
    raw_documents = _request_kakao_category_area(
        normalized_code,
        longitude=center_longitude,
        latitude=center_latitude,
        radius_m=search_radius_m,
        split_depth=0,
        stats=stats,
    )
    documents, duplicate_count = _deduplicate_documents(raw_documents)
    stats.duplicate_document_count = duplicate_count
    metadata = stats.to_metadata(
        complete=True,
        place_count=len(documents),
    )
    metadata["radius_m"] = search_radius_m
    return KakaoDocuments(documents, metadata=metadata)


def _validated_document_coordinates(
    item: dict[str, Any],
    *,
    category_group_code: str,
) -> tuple[float, float]:
    try:
        longitude = _valid_coordinate(
            item.get("x"),
            minimum=-180,
            maximum=180,
            name="document.x",
        )
        latitude = _valid_coordinate(
            item.get("y"),
            minimum=-90,
            maximum=90,
            name="document.y",
        )
    except ValueError as exc:
        raise KakaoResponseValidationError(str(exc)) from exc
    returned_code = str(item.get("category_group_code") or "").strip()
    if returned_code and returned_code != category_group_code:
        raise KakaoResponseValidationError(
            "카카오 Local API가 요청과 다른 category_group_code 문서를 "
            "반환했습니다."
        )
    if not str(item.get("place_name") or "").strip():
        raise KakaoResponseValidationError(
            "카카오 Local API 문서에 place_name이 없습니다."
        )
    return longitude, latitude


def _row_dedupe_key(row: dict[str, Any]) -> tuple[object, ...]:
    place_id = str(row.get("place_id") or "").strip()
    if place_id:
        return ("id", place_id)
    return (
        "fallback",
        _normalized_identity_text(row.get("place_name")),
        round(float(row["map_x"]), 7),
        round(float(row["map_y"]), 7),
        _normalized_identity_text(row.get("address")),
    )


def search_kakao_nearby(
    festival: dict[str, Any],
    *,
    radius_m: float = MAX_NEARBY_DISTANCE_M,
) -> pd.DataFrame:
    """카카오 장소를 완전 검색하고 실제 직선거리로 반경을 제한합니다."""
    center_lon = _valid_coordinate(
        festival.get("map_x"),
        minimum=-180,
        maximum=180,
        name="festival.map_x",
    )
    center_lat = _valid_coordinate(
        festival.get("map_y"),
        minimum=-90,
        maximum=90,
        name="festival.map_y",
    )
    normalized_radius_m = _positive_finite_radius(radius_m)
    rows: list[dict[str, Any]] = []
    category_metadata: dict[str, dict[str, Any]] = {}
    outside_radius_count = 0

    for category_group_code, broad_category in KAKAO_CATEGORY_GROUPS.items():
        items = request_kakao_category(
            category_group_code,
            longitude=center_lon,
            latitude=center_lat,
            radius_m=math.ceil(normalized_radius_m),
        )
        item_metadata = getattr(items, "metadata", None)
        if isinstance(item_metadata, dict):
            category_metadata[category_group_code] = dict(item_metadata)
        else:
            category_metadata[category_group_code] = {
                "complete": True,
                "place_count": len(items),
            }
        for item in items:
            if not isinstance(item, dict):
                raise KakaoResponseValidationError(
                    "카카오 장소 결과에 객체가 아닌 값이 있습니다."
                )
            longitude, latitude = _validated_document_coordinates(
                item,
                category_group_code=category_group_code,
            )
            distance_m = haversine_distance_m(
                center_lat,
                center_lon,
                latitude,
                longitude,
            )
            if distance_m > normalized_radius_m:
                outside_radius_count += 1
                continue
            rows.append(
                {
                    "place_id": str(item.get("id") or "").strip(),
                    "place_name": str(item["place_name"]).strip(),
                    "category": broad_category,
                    "category_group_code": category_group_code,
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

    rows.sort(key=lambda row: float(row["distance_m"]))
    unique_rows: list[dict[str, Any]] = []
    seen: set[tuple[object, ...]] = set()
    duplicate_count = 0
    for row in rows:
        key = _row_dedupe_key(row)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique_rows.append(row)

    result = pd.DataFrame(unique_rows, columns=EMPTY_COLUMNS)
    total_requests = sum(
        int(metadata.get("request_count", 0))
        for metadata in category_metadata.values()
    )
    collection_metadata = {
        "complete": all(
            metadata.get("complete") is True
            for metadata in category_metadata.values()
        ),
        "radius_m": normalized_radius_m,
        "category_group_count": len(KAKAO_CATEGORY_GROUPS),
        "category_groups": category_metadata,
        "request_count": total_requests,
        "within_radius_place_count": len(result),
        "outside_radius_document_count": outside_radius_count,
        "cross_category_duplicate_count": duplicate_count,
    }
    result.attrs["collection_metadata"] = collection_metadata
    return result.reset_index(drop=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv_atomically(frame: pd.DataFrame, output_path: Path) -> None:
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        frame[EMPTY_COLUMNS].to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
            float_format="%.10g",
        )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_json_atomically(value: dict[str, Any], output_path: Path) -> None:
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def collect_offline_nearby_places(
    *,
    festival_master_path: Path = DEFAULT_FESTIVAL_MASTER_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    radius_m: float = MAX_NEARBY_DISTANCE_M,
    collected_at: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """모든 축제를 먼저 완전 수집한 뒤 CSV와 검증 메타데이터를 저장합니다."""
    festival_master_path = Path(festival_master_path)
    festivals = pd.read_csv(
        festival_master_path,
        encoding="utf-8-sig",
        dtype={"festival_id": str},
    )
    required = {"festival_id", "festival_name", "map_x", "map_y"}
    missing = required.difference(festivals.columns)
    if missing:
        raise ValueError(
            f"{festival_master_path} is missing columns: {sorted(missing)}"
        )
    if festivals.empty:
        raise ValueError(f"{festival_master_path} contains no festivals")
    festival_ids = festivals["festival_id"].fillna("").astype(str).str.strip()
    if festival_ids.eq("").any() or festival_ids.duplicated().any():
        raise ValueError("festival_master has blank or duplicate festival_id")

    normalized_radius_m = _positive_finite_radius(radius_m)
    captured_at = collected_at or datetime.now(tz=KST)
    if captured_at.tzinfo is None:
        captured_at = captured_at.replace(tzinfo=KST)
    captured_at = captured_at.astimezone(KST)

    # API/검증 실패 시 기존 오프라인 스냅샷을 하나도 덮어쓰지 않습니다.
    collected: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    for festival in festivals.itertuples(index=False):
        festival_id = str(festival.festival_id).strip()
        frame = search_kakao_nearby(
            {
                "festival_id": festival_id,
                "festival_name": str(festival.festival_name).strip(),
                "map_x": festival.map_x,
                "map_y": festival.map_y,
            },
            radius_m=normalized_radius_m,
        )
        collection_metadata = dict(
            frame.attrs.get("collection_metadata", {})
        )
        if collection_metadata.get("complete") is not True:
            raise KakaoIncompleteSearchError(
                f"{festival_id} 카카오 장소 수집 완전성을 확인할 수 없습니다.",
                metadata=collection_metadata,
            )
        if frame.empty:
            raise KakaoIncompleteSearchError(
                f"{festival_id} 카카오 장소 결과가 비어 있습니다.",
                metadata=collection_metadata,
            )
        metadata = {
            "festival_id": festival_id,
            "festival_name": str(festival.festival_name).strip(),
            "source": "kakao_local_search",
            "source_url": KAKAO_CATEGORY_SEARCH_URL,
            "source_documentation_url": KAKAO_LOCAL_API_DOC_URL,
            "collected_at": captured_at.isoformat(),
            **collection_metadata,
        }
        collected[festival_id] = (frame, metadata)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_metadata: dict[str, dict[str, Any]] = {}
    for festival_id, (frame, metadata) in collected.items():
        output_path = output_dir / f"{festival_id}_nearby_1km.csv"
        metadata_path = (
            output_dir / f"{festival_id}_nearby_1km.metadata.json"
        )
        _write_csv_atomically(frame, output_path)
        metadata["csv_row_count"] = len(frame)
        metadata["csv_sha256"] = _file_sha256(output_path)
        _write_json_atomically(metadata, metadata_path)
        saved_metadata[festival_id] = metadata
    return saved_metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Collect complete Kakao category-search snapshots around festivals."
        ),
    )
    parser.add_argument(
        "--festival-master",
        type=Path,
        default=DEFAULT_FESTIVAL_MASTER_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--radius-m",
        type=float,
        default=MAX_NEARBY_DISTANCE_M,
    )
    args = parser.parse_args(argv)
    saved = collect_offline_nearby_places(
        festival_master_path=args.festival_master,
        output_dir=args.output_dir,
        radius_m=args.radius_m,
    )
    for festival_id, metadata in saved.items():
        print(
            f"saved {festival_id}: {metadata['csv_row_count']:,} places, "
            f"{metadata['request_count']:,} API requests"
        )


if __name__ == "__main__":
    main()
