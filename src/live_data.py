"""예측 전에 축제·주변 장소·날씨 데이터를 자동으로 보강합니다."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests

try:
    from .collect_bus_stops import (
        BUS_PROFILE_SOURCE,
        BUS_PROFILE_SOURCE_DATE,
        BUS_STOP_SOURCE,
        BUS_STOP_SOURCE_DATE,
        load_bus_stops_for_festival,
    )
    from .collect_kakao import haversine_distance_m, search_kakao_nearby
    from .collect_tourapi import get_location_based_places, keep_supported_festivals, search_festivals
    from .config import (
        CACHE_DIR,
        KAKAO_REST_API_KEY,
        LIVE_DATA_CACHE_HOURS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        PARKING_LIVE_CACHE_MINUTES,
        PARKING_PORTAL_FALLBACK_ENABLED,
        PARKING_SERVICE_KEY,
        PARKING_STALE_MINUTES,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from .features import normalize_festival_period
    from .parking_live import (
        OFFICIAL_SOURCE,
        PUBLIC_PORTAL_SOURCE,
        fetch_best_effort_live_parking,
        fetch_official_live_parking,
        fetch_public_portal_live_parking,
    )
    from .parking_access import apply_verified_visitor_parking_access
    from .predict import load_nearby_places_for_festival
except ImportError:
    from collect_bus_stops import (
        BUS_PROFILE_SOURCE,
        BUS_PROFILE_SOURCE_DATE,
        BUS_STOP_SOURCE,
        BUS_STOP_SOURCE_DATE,
        load_bus_stops_for_festival,
    )
    from collect_kakao import haversine_distance_m, search_kakao_nearby
    from collect_tourapi import get_location_based_places, keep_supported_festivals, search_festivals
    from config import (
        CACHE_DIR,
        KAKAO_REST_API_KEY,
        LIVE_DATA_CACHE_HOURS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        PARKING_LIVE_CACHE_MINUTES,
        PARKING_PORTAL_FALLBACK_ENABLED,
        PARKING_SERVICE_KEY,
        PARKING_STALE_MINUTES,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from features import normalize_festival_period
    from parking_live import (
        OFFICIAL_SOURCE,
        PUBLIC_PORTAL_SOURCE,
        fetch_best_effort_live_parking,
        fetch_official_live_parking,
        fetch_public_portal_live_parking,
    )
    from parking_access import apply_verified_visitor_parking_access
    from predict import load_nearby_places_for_festival


KMA_FORECAST_URL = (
    "https://apis.data.go.kr/1360000/"
    "VilageFcstInfoService_2.0/getVilageFcst"
)
KMA_BASE_TIMES = (2, 5, 8, 11, 14, 17, 20, 23)
TOURAPI_CATEGORY_NAMES = {
    "12": "관광",
    "14": "문화",
    "15": "행사",
    "25": "여행",
    "28": "레포츠",
    "32": "숙박",
    "38": "쇼핑",
    "39": "음식",
}
NEARBY_PLACE_COLUMNS = [
    "place_name",
    "category",
    "distance_m",
    "map_x",
    "map_y",
    "place_url",
]
PUBLIC_PARKING_DESIGNATIONS = (
    "공영",
    "공공",
    "노상",
    "환승",
    "public parking",
    "municipal parking",
    "street parking",
    "park and ride",
    "park-and-ride",
)
RESTRICTED_PARKING_DESIGNATIONS = (
    "아파트",
    "학교",
    "초등학교",
    "중학교",
    "고등학교",
    "대학교",
    "유치원",
    "빌라",
    "오피스텔",
)
LIVE_PARKING_RECOMMENDATION_BASES = {
    OFFICIAL_SOURCE: "official_openapi_live_parking",
    PUBLIC_PORTAL_SOURCE: "public_operator_live_parking",
}
KAKAO_CACHE_SCHEMA_VERSION = 2
KAKAO_COLLECTION_METADATA_FIELDS = (
    "complete",
    "radius_m",
    "category_group_count",
    "category_groups",
    "request_count",
    "within_radius_place_count",
    "outside_radius_document_count",
    "cross_category_duplicate_count",
)


def _cache_path(festival_id: str, kind: str) -> Path:
    return CACHE_DIR / f"{festival_id}_{kind}.json"


def _read_cache(festival_id: str, kind: str) -> dict[str, Any] | None:
    path = _cache_path(festival_id, kind)
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_cache(
    festival_id: str,
    kind: str,
    data: Any,
    fetched_at: datetime,
    *,
    schema_version: int | None = None,
    collection_metadata: dict[str, Any] | None = None,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"fetched_at": fetched_at.isoformat(), "data": data}
    if schema_version is not None:
        payload["schema_version"] = schema_version
    if collection_metadata is not None:
        payload["collection_metadata"] = collection_metadata

    def json_default(value: Any) -> Any:
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(f"JSON으로 저장할 수 없는 값입니다: {type(value).__name__}")

    _cache_path(festival_id, kind).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )


def _cache_is_fresh(
    cache: dict[str, Any] | None,
    now: datetime,
    *,
    max_age: timedelta | None = None,
) -> bool:
    if not cache or not cache.get("fetched_at"):
        return False
    try:
        fetched_at = datetime.fromisoformat(str(cache["fetched_at"]))
    except ValueError:
        return False
    if fetched_at.tzinfo is not None and now.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=None)
    if fetched_at.tzinfo is None and now.tzinfo is not None:
        now = now.replace(tzinfo=None)
    age = now - fetched_at
    allowed_age = max_age or timedelta(hours=LIVE_DATA_CACHE_HOURS)
    return timedelta(0) <= age <= allowed_age


def _metadata(
    source: str,
    *,
    fetched_at: str | None = None,
    is_cached: bool = False,
    is_estimated: bool = False,
    note: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "source": source,
        "is_cached": is_cached,
        "is_estimated": is_estimated,
    }
    if fetched_at:
        result["fetched_at"] = fetched_at
    if note:
        result["note"] = note
    return result


def _trusted_kakao_cache(
    cache: dict[str, Any] | None,
) -> bool:
    """새 완전성 계약으로 저장된 Kakao 캐시만 신뢰합니다."""
    if not cache or cache.get("schema_version") != KAKAO_CACHE_SCHEMA_VERSION:
        return False
    if not isinstance(cache.get("data"), list):
        return False
    collection_metadata = cache.get("collection_metadata")
    return (
        isinstance(collection_metadata, dict)
        and collection_metadata.get("complete") is True
    )


def _kakao_frame_from_cache(cache: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(cache["data"])
    frame.attrs["collection_metadata"] = dict(
        cache["collection_metadata"]
    )
    return _normalize_nearby_places(frame)


def _kakao_metadata(
    source: str,
    *,
    collection_metadata: dict[str, Any],
    fetched_at: str | None = None,
    is_cached: bool = False,
    note: str | None = None,
) -> dict[str, Any]:
    result = _metadata(
        source,
        fetched_at=fetched_at,
        is_cached=is_cached,
        note=note,
    )
    result["cache_schema_version"] = KAKAO_CACHE_SCHEMA_VERSION
    for field in KAKAO_COLLECTION_METADATA_FIELDS:
        if field in collection_metadata:
            result[field] = collection_metadata[field]
    return result


def _offline_kakao_snapshot_metadata(
    festival_id: str,
) -> dict[str, Any] | None:
    path = (
        RAW_DIR
        / "nearby_places"
        / f"{festival_id}_nearby_1km.metadata.json"
    )
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(value, dict)
        or value.get("festival_id") != festival_id
        or value.get("source") != "kakao_local_search"
        or value.get("complete") is not True
    ):
        return None
    fields = (
        "source",
        "source_url",
        "source_documentation_url",
        "collected_at",
        "complete",
        "radius_m",
        "category_group_count",
        "category_groups",
        "request_count",
        "within_radius_place_count",
        "outside_radius_document_count",
        "cross_category_duplicate_count",
        "csv_row_count",
        "csv_sha256",
    )
    return {field: value[field] for field in fields if field in value}


def _with_offline_kakao_metadata(
    metadata: dict[str, Any],
    festival_id: str,
) -> dict[str, Any]:
    offline = _offline_kakao_snapshot_metadata(festival_id)
    if offline is not None:
        metadata["offline_snapshot"] = offline
    return metadata


def load_local_festival(festival_id: str) -> dict[str, Any]:
    if festival_id not in SUPPORTED_FESTIVALS:
        raise ValueError(f"지원하지 않는 festival_id입니다: {festival_id}")
    path = RAW_DIR / "festival_master.csv"
    festivals = pd.read_csv(path)
    matched = festivals[festivals["festival_id"] == festival_id]
    if matched.empty:
        raise ValueError(f"축제 기준 정보를 찾을 수 없습니다: {festival_id}")
    return matched.iloc[0].dropna().to_dict()


def _festival_from_tourapi(
    festival_id: str,
    base: dict[str, Any],
) -> dict[str, Any] | None:
    event_year = str(base["eventstartdate"])[:4]
    festivals = search_festivals(
        f"{event_year}0101",
        f"{event_year}1231",
        area_code=6,
        num_of_rows=100,
        max_pages=5,
    )
    supported = keep_supported_festivals(festivals)
    if supported.empty:
        return None
    matched = supported[supported["festival_id"] == festival_id]
    if matched.empty:
        return None

    remote = matched.iloc[0].dropna().to_dict()
    result = dict(base)
    factual_fields = (
        "content_id",
        "festival_name",
        "eventstartdate",
        "eventenddate",
        "start_date",
        "end_date",
        "days",
        "map_x",
        "map_y",
        "addr",
        "tel",
        "first_image",
    )
    for field in factual_fields:
        if field in remote and str(remote[field]).strip():
            result[field] = remote[field]
    return normalize_festival_period(result)


def get_live_festival(
    festival_id: str,
    *,
    now: datetime | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    now = now or datetime.now()
    base = load_local_festival(festival_id)
    cache = _read_cache(festival_id, "festival")

    if not force_refresh and _cache_is_fresh(cache, now):
        return dict(cache["data"]), _metadata(
            "tourapi_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
        )

    if TOUR_API_KEY:
        try:
            refreshed = _festival_from_tourapi(festival_id, base)
            if refreshed is not None:
                _write_cache(festival_id, "festival", refreshed, now)
                return refreshed, _metadata("tourapi", fetched_at=now.isoformat())
        except (RuntimeError, ValueError, requests.RequestException):
            pass

    if cache and isinstance(cache.get("data"), dict):
        return dict(cache["data"]), _metadata(
            "tourapi_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
            note="TourAPI 갱신 실패로 이전 캐시를 사용했습니다.",
        )
    return base, _metadata(
        "local_master",
        note="TourAPI 키가 없거나 조회에 실패하여 저장된 기준 정보를 사용했습니다.",
    )


def _normalize_nearby_places(places: pd.DataFrame) -> pd.DataFrame:
    source_attrs = dict(places.attrs)
    if places.empty:
        empty = pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
        empty.attrs.update(source_attrs)
        return empty
    result = places.copy()
    result["distance_m"] = pd.to_numeric(result["distance_m"], errors="coerce")
    result = result[result["distance_m"].between(0, MAX_NEARBY_DISTANCE_M)]
    result["category"] = (
        result.get("category", pd.Series(index=result.index, dtype=object))
        .fillna("기타")
        .astype(str)
        .map(lambda value: TOURAPI_CATEGORY_NAMES.get(value, value))
    )
    result["place_name"] = result["place_name"].fillna("주변 장소").astype(str)
    for coordinate in ("map_x", "map_y"):
        if coordinate not in result:
            result[coordinate] = pd.NA
        result[coordinate] = pd.to_numeric(result[coordinate], errors="coerce")

    # External APIs and offline snapshots occasionally contain only one
    # coordinate, a non-numeric value, or an out-of-range value.  Automatic
    # prediction can still use that row's already-validated radial distance,
    # but downstream route construction must see the coordinate pair as
    # unavailable instead of receiving a malformed half-pair.  Manual API
    # input remains strict through ``NearbyPlace`` validation, and direct
    # prediction callers remain strict in ``_recalculate_coordinate_distances``.
    valid_coordinate_pair = (
        result["map_x"].between(-180, 180)
        & result["map_y"].between(-90, 90)
    )
    result.loc[~valid_coordinate_pair, ["map_x", "map_y"]] = pd.NA
    if "place_url" not in result:
        result["place_url"] = ""
    result["place_url"] = result["place_url"].fillna("").astype(str).str.strip()
    normalized = result[NEARBY_PLACE_COLUMNS].reset_index(drop=True)
    normalized.attrs.update(source_attrs)
    return normalized


def get_live_nearby_places(
    festival_id: str,
    festival: dict[str, Any],
    *,
    now: datetime | None = None,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    now = now or datetime.now()
    cache = _read_cache(festival_id, "nearby")
    if not force_refresh and _cache_is_fresh(cache, now):
        return _normalize_nearby_places(pd.DataFrame(cache["data"])), _metadata(
            "tourapi_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
        )

    if TOUR_API_KEY:
        try:
            places = get_location_based_places(
                float(festival["map_x"]),
                float(festival["map_y"]),
                radius=MAX_NEARBY_DISTANCE_M,
                num_of_rows=MAX_NEARBY_PLACES,
            )
            places = _normalize_nearby_places(places)
            _write_cache(
                festival_id,
                "nearby",
                places.to_dict(orient="records"),
                now,
            )
            return places, _metadata("tourapi", fetched_at=now.isoformat())
        except (RuntimeError, ValueError, requests.RequestException):
            pass

    if cache and isinstance(cache.get("data"), list):
        return _normalize_nearby_places(pd.DataFrame(cache["data"])), _metadata(
            "tourapi_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
            note="TourAPI 갱신 실패로 이전 캐시를 사용했습니다.",
        )
    places = _normalize_nearby_places(load_nearby_places_for_festival(festival_id))
    metadata = _metadata(
        "local_csv",
        note="TourAPI 키가 없거나 조회에 실패하여 저장된 주변 장소를 사용했습니다.",
    )
    offline = _offline_kakao_snapshot_metadata(festival_id)
    if offline is not None:
        metadata["offline_snapshot"] = offline
    return places, metadata


def get_local_bus_stops(
    festival_id: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """공식 좌표 스냅샷에서 축제장 1km 버스정류장을 불러옵니다."""
    try:
        stops = load_bus_stops_for_festival(festival_id)
    except (FileNotFoundError, OSError, ValueError):
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), _metadata(
            "bus_stop_snapshot_unavailable",
            note="버스정류장 좌표 스냅샷을 사용할 수 없습니다.",
        )
    profile_count = int(
        stops.get(
            "historical_profile_available",
            pd.Series(False, index=stops.index),
        ).map(
            lambda value: (
                value is True
                or str(value).strip().lower() in {"1", "true", "yes"}
            )
        ).sum()
    )
    metadata = _metadata(BUS_STOP_SOURCE)
    metadata.update(
        {
            "source_date": BUS_STOP_SOURCE_DATE,
            "count": len(stops),
            "historical_profile_source": BUS_PROFILE_SOURCE,
            "historical_profile_source_date": BUS_PROFILE_SOURCE_DATE,
            "historical_profile_stop_count": profile_count,
            "historical_profile_is_live": False,
        }
    )
    return stops, metadata


def get_kakao_nearby_places(
    festival_id: str,
    festival: dict[str, Any],
    *,
    now: datetime | None = None,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """카카오 Local API에서 축제장 주변 장소를 조회합니다."""
    now = now or datetime.now()
    cache = _read_cache(festival_id, "kakao_nearby")
    cache_is_trusted = _trusted_kakao_cache(cache)
    if (
        not force_refresh
        and cache_is_trusted
        and _cache_is_fresh(cache, now)
    ):
        collection_metadata = dict(cache["collection_metadata"])
        return _kakao_frame_from_cache(cache), _kakao_metadata(
            "kakao_local_search_cache",
            collection_metadata=collection_metadata,
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
        )
    if not KAKAO_REST_API_KEY:
        if cache_is_trusted:
            collection_metadata = dict(cache["collection_metadata"])
            return _kakao_frame_from_cache(cache), _kakao_metadata(
                "kakao_local_search_cache",
                collection_metadata=collection_metadata,
                fetched_at=cache.get("fetched_at"),
                is_cached=True,
                note=(
                    "카카오 API 키가 없어 완전성이 확인된 이전 캐시를 "
                    "사용했습니다."
                ),
            )
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), (
            _with_offline_kakao_metadata(
                _metadata(
                    "kakao_not_configured",
                    note="카카오 REST API 키가 설정되지 않았습니다.",
                ),
                festival_id,
            )
        )
    try:
        places = search_kakao_nearby(festival)
        collection_metadata = dict(
            places.attrs.get("collection_metadata", {})
        )
        if collection_metadata.get("complete") is not True:
            raise RuntimeError(
                "카카오 장소 수집 완전성 metadata가 없습니다."
            )
        places = _normalize_nearby_places(places)
        _write_cache(
            festival_id,
            "kakao_nearby",
            places.to_dict(orient="records"),
            now,
            schema_version=KAKAO_CACHE_SCHEMA_VERSION,
            collection_metadata=collection_metadata,
        )
        return places, _kakao_metadata(
            "kakao_local_search",
            collection_metadata=collection_metadata,
            fetched_at=now.isoformat(),
        )
    except requests.HTTPError as exc:
        status_code = getattr(exc.response, "status_code", None)
        status_text = f" HTTP {status_code}" if status_code else ""
        unavailable = _metadata(
            "kakao_unavailable",
            note=f"카카오 Local API 인증 또는 요청에 실패했습니다.{status_text}",
        )
    except (RuntimeError, ValueError, requests.RequestException):
        unavailable = _metadata(
            "kakao_unavailable",
            note="카카오 장소 조회에 실패해 다른 장소 데이터만 사용했습니다.",
        )
    if cache_is_trusted:
        collection_metadata = dict(cache["collection_metadata"])
        return _kakao_frame_from_cache(cache), _kakao_metadata(
            "kakao_local_search_cache",
            collection_metadata=collection_metadata,
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
            note="카카오 장소 갱신에 실패하여 이전 값을 사용했습니다.",
        )
    return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), (
        _with_offline_kakao_metadata(unavailable, festival_id)
    )


def _merge_nearby_places(*frames: pd.DataFrame) -> pd.DataFrame:
    available = [frame for frame in frames if not frame.empty]
    if not available:
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
    result = pd.concat(available, ignore_index=True)
    result["_dedupe_name"] = (
        result["place_name"].astype(str).str.replace(r"\s+", "", regex=True).str.lower()
    )
    for coordinate in ("map_x", "map_y"):
        if coordinate not in result:
            result[coordinate] = pd.NA
        result[coordinate] = pd.to_numeric(result[coordinate], errors="coerce")
    has_coordinates = result["map_x"].notna() & result["map_y"].notna()
    result["_dedupe_coordinate"] = ""
    result.loc[has_coordinates, "_dedupe_coordinate"] = (
        result.loc[has_coordinates, "map_x"].round(5).astype(str)
        + ":"
        + result.loc[has_coordinates, "map_y"].round(5).astype(str)
    )
    result["_dedupe_key"] = (
        result["_dedupe_name"] + "|" + result["_dedupe_coordinate"]
    )
    if "place_url" not in result:
        result["place_url"] = ""
    result["place_url"] = result["place_url"].fillna("").astype(str).str.strip()
    result["_merged_place_url"] = result.groupby("_dedupe_key")[
        "place_url"
    ].transform(
        lambda values: next((value for value in values if value), "")
    )
    result = result.sort_values("distance_m").drop_duplicates("_dedupe_key")

    # 좌표가 없는 같은 이름의 TourAPI/CSV 행은 좌표가 있는 장소가 있으면
    # 그 장소의 보조 정보로 간주합니다. 좌표가 서로 다른 동명 장소는 유지합니다.
    coordinate_names = set(
        result.loc[
            result["_dedupe_coordinate"].ne(""),
            "_dedupe_name",
        ]
    )
    result = result[
        result["_dedupe_coordinate"].ne("")
        | ~result["_dedupe_name"].isin(coordinate_names)
    ]
    result["place_url"] = result["_merged_place_url"]
    result = result.drop(
        columns=[
            "_merged_place_url",
            "_dedupe_name",
            "_dedupe_coordinate",
            "_dedupe_key",
        ]
    )
    return result.sort_values("distance_m").reset_index(drop=True)


def _revalidate_nearby_coordinate_distances(
    nearby: pd.DataFrame,
    festival: dict[str, Any],
) -> pd.DataFrame:
    """좌표가 있는 장소의 거리를 서버에서 다시 계산해 1km로 제한합니다."""
    if nearby.empty:
        return nearby.copy()
    result = nearby.copy()
    keep_indexes: list[object] = []
    center_latitude = float(festival["map_y"])
    center_longitude = float(festival["map_x"])
    for index, place in result.iterrows():
        latitude = _valid_coordinate(place.get("map_y"), latitude=True)
        longitude = _valid_coordinate(place.get("map_x"), latitude=False)
        raw_latitude = place.get("map_y")
        raw_longitude = place.get("map_x")
        has_latitude = raw_latitude is not None and not pd.isna(raw_latitude)
        has_longitude = raw_longitude is not None and not pd.isna(raw_longitude)
        if not has_latitude and not has_longitude:
            keep_indexes.append(index)
            continue
        if latitude is None or longitude is None:
            continue
        distance = haversine_distance_m(
            center_latitude,
            center_longitude,
            latitude,
            longitude,
        )
        if distance <= MAX_NEARBY_DISTANCE_M:
            result.at[index, "distance_m"] = round(distance, 1)
            keep_indexes.append(index)
    return (
        result.loc[keep_indexes]
        .sort_values("distance_m", kind="stable")
        .reset_index(drop=True)
    )


def _refresh_parking_freshness(
    records: list[dict[str, Any]],
    now: datetime,
) -> list[dict[str, Any]]:
    refreshed = []
    stale_after_seconds = PARKING_STALE_MINUTES * 60
    for record in records:
        item = dict(record)
        updated_text = str(item.get("updated_at") or "").strip()
        try:
            updated_at = datetime.fromisoformat(updated_text)
        except ValueError:
            updated_at = None
        if updated_at is None:
            item["age_seconds"] = None
            item["freshness"] = "unknown"
            item["is_fresh"] = False
        else:
            current = now
            if updated_at.tzinfo is not None and current.tzinfo is None:
                current = current.replace(tzinfo=updated_at.tzinfo)
            elif updated_at.tzinfo is None and current.tzinfo is not None:
                updated_at = updated_at.replace(tzinfo=current.tzinfo)
            age_seconds = (current - updated_at).total_seconds()
            item["age_seconds"] = max(0, round(age_seconds))
            item["freshness"] = (
                "fresh"
                if -60 <= age_seconds <= stale_after_seconds
                else "stale"
            )
            item["is_fresh"] = item["freshness"] == "fresh"
        refreshed.append(item)
    return refreshed


def _parking_metadata(
    records: list[dict[str, Any]],
    *,
    is_cached: bool,
    fetched_at: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    sources = sorted(
        {
            str(item.get("source"))
            for item in records
            if item.get("source")
        }
    )
    metadata: dict[str, Any] = {
        "source": (
            sources[0]
            if len(sources) == 1
            else "mixed"
            if sources
            else "none"
        ),
        "sources": sources,
        "record_count": len(records),
        "fresh_count": sum(bool(item.get("is_fresh")) for item in records),
        "is_available": bool(records),
        "is_cached": is_cached,
        "is_estimated": False,
    }
    if fetched_at:
        metadata["fetched_at"] = fetched_at
    if note:
        metadata["note"] = note
    return metadata


def get_live_parking(
    festival_id: str,
    *,
    now: datetime | None = None,
    force_refresh: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """공식 API 우선, 공개 포털 fallback 순으로 주차 현황을 조회합니다."""
    now = now or datetime.now()
    cache = _read_cache(festival_id, "parking_live")
    cache_age = timedelta(minutes=PARKING_LIVE_CACHE_MINUTES)
    if (
        not force_refresh
        and _cache_is_fresh(cache, now, max_age=cache_age)
        and isinstance(cache.get("data"), list)
    ):
        records = _refresh_parking_freshness(list(cache["data"]), now)
        return records, _parking_metadata(
            records,
            is_cached=True,
            fetched_at=cache.get("fetched_at"),
        )

    fresh_for = timedelta(minutes=PARKING_STALE_MINUTES)
    if PARKING_SERVICE_KEY and PARKING_PORTAL_FALLBACK_ENABLED:
        records = fetch_best_effort_live_parking(
            PARKING_SERVICE_KEY,
            now=now,
            fresh_for=fresh_for,
        )
    elif PARKING_SERVICE_KEY:
        records = fetch_official_live_parking(
            PARKING_SERVICE_KEY,
            now=now,
            fresh_for=fresh_for,
        )
    elif PARKING_PORTAL_FALLBACK_ENABLED:
        records = fetch_public_portal_live_parking(
            now=now,
            fresh_for=fresh_for,
        )
    else:
        records = []

    if records:
        _write_cache(festival_id, "parking_live", records, now)
        return records, _parking_metadata(
            records,
            is_cached=False,
            fetched_at=now.isoformat(),
            note=(
                "공개 주차포털 fallback은 운영 계약이 보장되지 않습니다."
                if any(
                    item.get("source") == "bisco_public_portal"
                    for item in records
                )
                else None
            ),
        )

    if cache and isinstance(cache.get("data"), list):
        cached_records = _refresh_parking_freshness(list(cache["data"]), now)
        return cached_records, _parking_metadata(
            cached_records,
            is_cached=True,
            fetched_at=cache.get("fetched_at"),
            note="주차 현황 갱신에 실패하여 이전 값을 사용했습니다.",
        )

    return [], _parking_metadata(
        [],
        is_cached=False,
        note="사용 가능한 실시간 주차 데이터가 없습니다.",
    )


def _is_parking_category(value: object) -> bool:
    normalized = str(value or "").strip().lower()
    return any(alias in normalized for alias in ("주차", "parking", "pk6"))


def _parking_designation_text(place: object) -> str:
    if isinstance(place, pd.Series):
        getter = place.get
    elif isinstance(place, dict):
        getter = place.get
    else:
        return ""
    values = []
    for field in ("place_name", "category", "address"):
        value = getter(field)
        if value is None or pd.isna(value):
            values.append("")
        else:
            values.append(str(value).strip().lower())
    return " ".join(values)


def _explicit_public_parking_designation(place: object) -> str | None:
    text = _parking_designation_text(place)
    return next(
        (
            designation
            for designation in PUBLIC_PARKING_DESIGNATIONS
            if designation in text
        ),
        None,
    )


def _has_restricted_parking_designation(place: object) -> bool:
    if _explicit_public_parking_designation(place) is not None:
        return False
    text = _parking_designation_text(place)
    return any(
        designation in text
        for designation in RESTRICTED_PARKING_DESIGNATIONS
    )


def _initialize_parking_recommendation_eligibility(
    nearby: pd.DataFrame,
) -> pd.DataFrame:
    result = nearby.copy()
    for field in (
        "recommendation_eligible",
        "recommendation_eligibility_source",
        "recommendation_eligibility_basis",
    ):
        if field not in result:
            result[field] = pd.NA

    for index, place in result.iterrows():
        if not _is_parking_category(place.get("category")):
            continue
        existing_eligibility = place.get("recommendation_eligible")
        if existing_eligibility is not None and not pd.isna(
            existing_eligibility
        ):
            continue
        designation = _explicit_public_parking_designation(place)
        if designation is None:
            result.at[index, "recommendation_eligible"] = False
            result.at[
                index,
                "recommendation_eligibility_source",
            ] = "place_inventory"
            result.at[
                index,
                "recommendation_eligibility_basis",
            ] = "public_access_not_verified"
            continue
        result.at[index, "recommendation_eligible"] = True
        result.at[
            index,
            "recommendation_eligibility_source",
        ] = "place_name"
        result.at[
            index,
            "recommendation_eligibility_basis",
        ] = f"explicit_public_parking_designation:{designation}"
    return result


def _parking_name_keys(value: object) -> set[str]:
    normalized = re.sub(
        r"[^0-9a-z가-힣]",
        "",
        str(value or "").strip().lower(),
    )
    if not normalized:
        return set()
    simplified = re.sub(r"(공영)?주차장$", "", normalized)
    return {key for key in (normalized, simplified) if len(key) >= 2}


def _valid_coordinate(value: object, *, latitude: bool) -> float | None:
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        return None
    limit = 90 if latitude else 180
    if not math.isfinite(coordinate) or not -limit <= coordinate <= limit:
        return None
    return coordinate


def _parking_record_distance(
    record: dict[str, Any],
    festival: dict[str, Any],
) -> float | None:
    latitude = _valid_coordinate(record.get("latitude"), latitude=True)
    longitude = _valid_coordinate(record.get("longitude"), latitude=False)
    if latitude is None or longitude is None:
        return None
    return haversine_distance_m(
        float(festival["map_y"]),
        float(festival["map_x"]),
        latitude,
        longitude,
    )


def _matching_parking_index(
    nearby: pd.DataFrame,
    record: dict[str, Any],
) -> int | None:
    if nearby.empty:
        return None
    parking_indexes = [
        index
        for index, row in nearby.iterrows()
        if _is_parking_category(row.get("category"))
        and not _has_restricted_parking_designation(row)
    ]
    if not parking_indexes:
        return None

    record_keys = _parking_name_keys(record.get("parking_name"))
    if not record_keys:
        return None
    latitude = _valid_coordinate(record.get("latitude"), latitude=True)
    longitude = _valid_coordinate(record.get("longitude"), latitude=False)
    if latitude is not None and longitude is not None:
        coordinate_matches = []
        for index in parking_indexes:
            if not (
                record_keys
                & _parking_name_keys(nearby.at[index, "place_name"])
            ):
                continue
            row_latitude = _valid_coordinate(
                nearby.at[index, "map_y"],
                latitude=True,
            )
            row_longitude = _valid_coordinate(
                nearby.at[index, "map_x"],
                latitude=False,
            )
            if row_latitude is None or row_longitude is None:
                continue
            distance = haversine_distance_m(
                latitude,
                longitude,
                row_latitude,
                row_longitude,
            )
            if distance <= 150:
                coordinate_matches.append((distance, index))
        if coordinate_matches:
            return min(coordinate_matches)[1]

    name_matches = [
        index
        for index in parking_indexes
        if record_keys & _parking_name_keys(nearby.at[index, "place_name"])
    ]
    return name_matches[0] if len(name_matches) == 1 else None


def attach_live_parking_to_nearby(
    nearby: pd.DataFrame,
    parking_records: list[dict[str, Any]],
    festival: dict[str, Any],
) -> tuple[pd.DataFrame, int, int]:
    """1km 주차 장소에 실시간 점유값을 붙이고 좌표가 있으면 신규 추가합니다."""
    result = _initialize_parking_recommendation_eligibility(nearby)
    matched_count = 0
    added_count = 0

    for record in parking_records:
        was_added = False
        distance_m = _parking_record_distance(record, festival)
        if distance_m is not None and distance_m > MAX_NEARBY_DISTANCE_M:
            continue

        matched_index = _matching_parking_index(result, record)
        if matched_index is None and distance_m is not None:
            matched_index = len(result)
            public_designation = _explicit_public_parking_designation(
                {
                    "place_name": record.get("parking_name"),
                    "category": "주차",
                    "address": record.get("address", ""),
                }
            )
            new_row = pd.DataFrame(
                [
                    {
                        "place_name": (
                            record.get("parking_name")
                            or "공영주차장"
                        ),
                        "category": "주차",
                        "distance_m": round(distance_m, 1),
                        "map_x": record.get("longitude"),
                        "map_y": record.get("latitude"),
                        "address": record.get("address", ""),
                        "place_url": record.get("source_url", ""),
                        "recommendation_eligible": (
                            public_designation is not None
                        ),
                        "recommendation_eligibility_source": (
                            "place_name"
                            if public_designation is not None
                            else "place_inventory"
                        ),
                        "recommendation_eligibility_basis": (
                            "explicit_public_parking_designation:"
                            f"{public_designation}"
                            if public_designation is not None
                            else "public_access_not_verified"
                        ),
                    }
                ]
            )
            result = (
                new_row
                if result.empty
                else pd.concat([result, new_row], ignore_index=True)
            )
            added_count += 1
            was_added = True
        elif matched_index is None:
            continue
        else:
            matched_count += 1

        live_source = str(record.get("source") or "").strip()
        live_basis = LIVE_PARKING_RECOMMENDATION_BASES.get(live_source)
        if live_basis is not None:
            result.at[matched_index, "recommendation_eligible"] = True
            result.at[
                matched_index,
                "recommendation_eligibility_source",
            ] = live_source
            result.at[
                matched_index,
                "recommendation_eligibility_basis",
            ] = f"{live_basis}_{'added' if was_added else 'matched'}"

        values = {
            "parking_id": record.get("parking_id"),
            "live_congestion_score": record.get("occupancy_score"),
            "live_congestion_level": record.get("congestion_level"),
            "live_congestion_source": record.get("source"),
            "live_observed_at": record.get("updated_at"),
            "live_is_fresh": bool(record.get("is_fresh")),
            "live_age_seconds": record.get("age_seconds"),
            "live_confidence": (
                "high"
                if record.get("source") == "bisco_parking_info_v2"
                else "medium"
            ),
            "parking_occupied": record.get("parking_count"),
            "parking_available": record.get("available_count"),
            "parking_capacity": record.get("max_count"),
        }
        for field, value in values.items():
            result.at[matched_index, field] = value

    return (
        result.sort_values("distance_m", kind="stable").reset_index(drop=True),
        matched_count,
        added_count,
    )


def lat_lon_to_kma_grid(latitude: float, longitude: float) -> tuple[int, int]:
    """기상청 단기예보 격자 변환식을 적용합니다."""
    re_km, grid_km = 6371.00877, 5.0
    slat1, slat2, olon, olat = map(math.radians, (30.0, 60.0, 126.0, 38.0))
    xo, yo = 43.0, 136.0
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(
        math.tan(math.pi * 0.25 + slat2 * 0.5)
        / math.tan(math.pi * 0.25 + slat1 * 0.5)
    )
    sf = (
        math.tan(math.pi * 0.25 + slat1 * 0.5) ** sn
        * math.cos(slat1)
        / sn
    )
    ro = re_km / grid_km * sf / math.tan(math.pi * 0.25 + olat * 0.5) ** sn
    ra = (
        re_km
        / grid_km
        * sf
        / math.tan(math.pi * 0.25 + math.radians(latitude) * 0.5) ** sn
    )
    theta = math.radians(longitude) - olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= sn
    return (
        int(ra * math.sin(theta) + xo + 1.5),
        int(ro - ra * math.cos(theta) + yo + 1.5),
    )


def _latest_kma_base(now: datetime) -> tuple[str, str]:
    available_at = now - timedelta(minutes=10)
    available_hours = [hour for hour in KMA_BASE_TIMES if hour <= available_at.hour]
    if available_hours:
        base = available_at
        hour = available_hours[-1]
    else:
        base = available_at - timedelta(days=1)
        hour = KMA_BASE_TIMES[-1]
    return base.strftime("%Y%m%d"), f"{hour:02d}00"


def _parse_rain_mm(value: Any) -> float:
    text = str(value or "").strip()
    if not text or "강수없음" in text:
        return 0.0
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return 0.0
    amount = float(match.group())
    return amount / 2 if "미만" in text else amount


def _extract_kma_weather(
    data: dict[str, Any],
    festival: dict[str, Any],
) -> list[dict[str, Any]]:
    response = data.get("response", {})
    header = response.get("header", {})
    if str(header.get("resultCode", "")) != "00":
        raise RuntimeError(f"기상청 API 오류: {header.get('resultMsg', 'unknown')}")
    items = response.get("body", {}).get("items", {}).get("item", [])
    if isinstance(items, dict):
        items = [items]

    slots: dict[tuple[str, int], dict[str, Any]] = {}
    for item in items:
        date_text = str(item.get("fcstDate", ""))
        time_text = str(item.get("fcstTime", "")).zfill(4)
        if len(date_text) != 8 or len(time_text) != 4:
            continue
        date_key = f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:]}"
        hour = int(time_text[:2])
        slot = slots.setdefault(
            (date_key, hour),
            {"date": date_key, "hour": hour, "temperature": None, "rain_mm": 0.0},
        )
        category = item.get("category")
        if category == "TMP":
            slot["temperature"] = float(item["fcstValue"])
        elif category == "PCP":
            slot["rain_mm"] = _parse_rain_mm(item.get("fcstValue"))
        elif category == "PTY" and str(item.get("fcstValue")) not in ("", "0"):
            slot["rain_mm"] = max(float(slot["rain_mm"]), 0.1)

    start_date = str(festival["start_date"])
    end_date = str(festival["end_date"])
    start_hour = int(festival.get("start_hour", 8))
    end_hour = int(festival.get("end_hour", 24))
    return [
        slot
        for (date_key, hour), slot in sorted(slots.items())
        if start_date <= date_key <= end_date
        and start_hour <= hour < end_hour
        and slot["temperature"] is not None
    ]


def _request_kma_forecast(
    festival: dict[str, Any],
    now: datetime,
) -> list[dict[str, Any]]:
    nx, ny = lat_lon_to_kma_grid(
        float(festival["map_y"]),
        float(festival["map_x"]),
    )
    base_date, base_time = _latest_kma_base(now)
    response = requests.get(
        KMA_FORECAST_URL,
        params={
            "serviceKey": PUBLIC_DATA_SERVICE_KEY,
            "pageNo": 1,
            "numOfRows": 2000,
            "dataType": "JSON",
            "base_date": base_date,
            "base_time": base_time,
            "nx": nx,
            "ny": ny,
        },
        timeout=15,
    )
    response.raise_for_status()
    return _extract_kma_weather(response.json(), festival)


def _weather_for_period(
    weather: list[dict[str, Any]],
    festival: dict[str, Any],
) -> list[dict[str, Any]]:
    start_date = str(festival["start_date"])
    end_date = str(festival["end_date"])
    start_hour = int(festival.get("start_hour", 8))
    end_hour = int(festival.get("end_hour", 24))
    return [
        item
        for item in weather
        if start_date <= str(item.get("date", "")) <= end_date
        and start_hour <= int(item.get("hour", -1)) < end_hour
    ]


def get_live_weather(
    festival_id: str,
    festival: dict[str, Any],
    *,
    now: datetime | None = None,
    force_refresh: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    now = now or datetime.now()
    cache = _read_cache(festival_id, "weather")
    cached_weather = (
        _weather_for_period(list(cache["data"]), festival)
        if cache and isinstance(cache.get("data"), list)
        else []
    )
    if not force_refresh and cached_weather and _cache_is_fresh(cache, now):
        return cached_weather, _metadata(
            "kma_short_term_forecast_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
            is_estimated=False,
        )

    if PUBLIC_DATA_SERVICE_KEY:
        try:
            weather = _request_kma_forecast(festival, now)
            if weather:
                _write_cache(festival_id, "weather", weather, now)
                return weather, _metadata(
                    "kma_short_term_forecast",
                    fetched_at=now.isoformat(),
                    is_estimated=False,
                )
        except (RuntimeError, ValueError, requests.RequestException):
            pass

    if cached_weather:
        return cached_weather, _metadata(
            "kma_short_term_forecast_cache",
            fetched_at=cache.get("fetched_at"),
            is_cached=True,
            is_estimated=False,
            note="기상청 예보 갱신 실패로 이전 캐시를 사용했습니다.",
        )
    return [], _metadata(
        "festival_default",
        is_estimated=True,
        note="예보 범위 밖이거나 조회에 실패하여 축제 기본 기온·강수량을 사용했습니다.",
    )


def build_live_prediction_input(
    festival_id: str,
    *,
    force_refresh: bool = False,
    now: datetime | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """세 데이터 소스를 결합해 예측 입력과 출처 메타데이터를 반환합니다."""
    now = now or datetime.now()
    festival, festival_meta = get_live_festival(
        festival_id,
        now=now,
        force_refresh=force_refresh,
    )
    nearby, nearby_meta = get_live_nearby_places(
        festival_id,
        festival,
        now=now,
        force_refresh=force_refresh,
    )
    kakao_nearby, kakao_meta = get_kakao_nearby_places(
        festival_id,
        festival,
        now=now,
        force_refresh=force_refresh,
    )
    bus_stops, bus_stops_meta = get_local_bus_stops(festival_id)
    nearby = _merge_nearby_places(nearby, kakao_nearby, bus_stops)
    parking_records, parking_meta = get_live_parking(
        festival_id,
        now=now,
        force_refresh=force_refresh,
    )
    nearby, parking_matched_count, parking_added_count = (
        attach_live_parking_to_nearby(
            nearby,
            parking_records,
            festival,
        )
    )
    nearby = _revalidate_nearby_coordinate_distances(nearby, festival)
    nearby = apply_verified_visitor_parking_access(nearby, festival_id)
    parking_meta["matched_count"] = parking_matched_count
    parking_meta["added_with_coordinates_count"] = parking_added_count
    parking_mask = nearby["category"].map(_is_parking_category)
    recommendation_eligible = nearby["recommendation_eligible"].map(
        lambda value: (
            value is True
            or str(value).strip().lower() in {"1", "true", "yes"}
        )
    )
    parking_meta["recommendation_eligible_count"] = int(
        (parking_mask & recommendation_eligible).sum()
    )
    parking_meta["recommendation_ineligible_count"] = int(
        (parking_mask & ~recommendation_eligible).sum()
    )
    weather, weather_meta = get_live_weather(
        festival_id,
        festival,
        now=now,
        force_refresh=force_refresh,
    )
    festival["weather_by_hour"] = weather

    metadata = {
        "festival": festival_meta,
        "nearby_places": {
            "source": "tourapi_kakao_bus_stops_and_parking",
            "is_cached": bool(nearby_meta.get("is_cached")),
            "is_estimated": False,
            "count": len(nearby),
            "sources": {
                "tourapi_or_local": nearby_meta,
                "kakao": kakao_meta,
                "bus_stops": bus_stops_meta,
            },
        },
        "parking_live": parking_meta,
        "weather": weather_meta,
        "expected_total_visitors": _metadata(
            "festival_master_estimate",
            is_estimated=True,
            note="TourAPI에는 예상 방문객 수가 없어 저장된 추정값을 사용했습니다.",
        ),
    }
    return festival, nearby, metadata
