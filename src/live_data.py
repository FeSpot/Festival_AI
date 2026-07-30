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
    from .collect_kakao import search_kakao_nearby
    from .collect_tourapi import get_location_based_places, keep_supported_festivals, search_festivals
    from .config import (
        CACHE_DIR,
        KAKAO_REST_API_KEY,
        LIVE_DATA_CACHE_HOURS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from .features import normalize_festival_period
    from .predict import load_nearby_places_for_festival
except ImportError:
    from collect_kakao import search_kakao_nearby
    from collect_tourapi import get_location_based_places, keep_supported_festivals, search_festivals
    from config import (
        CACHE_DIR,
        KAKAO_REST_API_KEY,
        LIVE_DATA_CACHE_HOURS,
        MAX_NEARBY_DISTANCE_M,
        MAX_NEARBY_PLACES,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from features import normalize_festival_period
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


def _write_cache(festival_id: str, kind: str, data: Any, fetched_at: datetime) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"fetched_at": fetched_at.isoformat(), "data": data}

    def json_default(value: Any) -> Any:
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(f"JSON으로 저장할 수 없는 값입니다: {type(value).__name__}")

    _cache_path(festival_id, kind).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )


def _cache_is_fresh(cache: dict[str, Any] | None, now: datetime) -> bool:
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
    return timedelta(0) <= age <= timedelta(hours=LIVE_DATA_CACHE_HOURS)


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
    if places.empty:
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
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
    if "place_url" not in result:
        result["place_url"] = ""
    result["place_url"] = result["place_url"].fillna("").astype(str).str.strip()
    return result[NEARBY_PLACE_COLUMNS].head(MAX_NEARBY_PLACES)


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
    return places, _metadata(
        "local_csv",
        note="TourAPI 키가 없거나 조회에 실패하여 저장된 주변 장소를 사용했습니다.",
    )


def get_kakao_nearby_places(
    festival: dict[str, Any],
    *,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """카카오 Local API에서 축제장 주변 장소를 조회합니다."""
    now = now or datetime.now()
    if not KAKAO_REST_API_KEY:
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), _metadata(
            "kakao_not_configured",
            note="카카오 REST API 키가 설정되지 않았습니다.",
        )
    try:
        places = search_kakao_nearby(festival)
        return _normalize_nearby_places(places), _metadata(
            "kakao_local_search",
            fetched_at=now.isoformat(),
        )
    except requests.HTTPError as exc:
        status_code = getattr(exc.response, "status_code", None)
        status_text = f" HTTP {status_code}" if status_code else ""
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), _metadata(
            "kakao_unavailable",
            note=f"카카오 Local API 인증 또는 요청에 실패했습니다.{status_text}",
        )
    except (RuntimeError, ValueError, requests.RequestException):
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS), _metadata(
            "kakao_unavailable",
            note="카카오 장소 조회에 실패해 다른 장소 데이터만 사용했습니다.",
        )


def _merge_nearby_places(*frames: pd.DataFrame) -> pd.DataFrame:
    available = [frame for frame in frames if not frame.empty]
    if not available:
        return pd.DataFrame(columns=NEARBY_PLACE_COLUMNS)
    result = pd.concat(available, ignore_index=True)
    result["_dedupe_name"] = (
        result["place_name"].astype(str).str.replace(r"\s+", "", regex=True).str.lower()
    )
    if "place_url" not in result:
        result["place_url"] = ""
    result["place_url"] = result["place_url"].fillna("").astype(str).str.strip()
    result["_merged_place_url"] = result.groupby("_dedupe_name")[
        "place_url"
    ].transform(
        lambda values: next((value for value in values if value), "")
    )
    result = result.sort_values("distance_m").drop_duplicates("_dedupe_name")
    result["place_url"] = result["_merged_place_url"]
    result = result.drop(columns="_merged_place_url")
    return result.drop(columns="_dedupe_name").head(MAX_NEARBY_PLACES)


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
    kakao_nearby, kakao_meta = get_kakao_nearby_places(festival, now=now)
    nearby = _merge_nearby_places(nearby, kakao_nearby)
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
            "source": "tourapi_and_kakao",
            "is_cached": bool(nearby_meta.get("is_cached")),
            "is_estimated": False,
            "count": len(nearby),
            "sources": {
                "tourapi_or_local": nearby_meta,
                "kakao": kakao_meta,
            },
        },
        "weather": weather_meta,
        "expected_total_visitors": _metadata(
            "festival_master_estimate",
            is_estimated=True,
            note="TourAPI에는 예상 방문객 수가 없어 저장된 추정값을 사용했습니다.",
        ),
    }
    return festival, nearby, metadata
