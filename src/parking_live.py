"""부산시설공단 공영주차장 실시간 혼잡도 수집·정규화 도구.

공식 공공데이터 API를 우선 사용합니다. 부산시설공단 통합주차포털의
공개 조회 API는 계약이 보장된 OpenAPI가 아니므로 명시적인 best-effort
fallback으로만 제공합니다.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Callable

import requests


OFFICIAL_API_URL = (
    "https://apis.data.go.kr/B552587/"
    "ParkingInfoService_v2/getParkingInfoList_v2"
)
OFFICIAL_DATASET_URL = "https://www.data.go.kr/data/15157490/openapi.do"
OFFICIAL_SOURCE = "bisco_parking_info_v2"

PUBLIC_PORTAL_API_URL = (
    "https://bsparking.bisco.or.kr/api/parking/realtime/list"
)
PUBLIC_PORTAL_URL = "https://bsparking.bisco.or.kr/realtimeparking"
PUBLIC_PORTAL_SOURCE = "bisco_public_portal"
PUBLIC_PORTAL_NOTE = (
    "부산시설공단 통합주차포털의 공개 웹 내부 endpoint로 계약과 지속성이 "
    "보장되지 않습니다. updated_at은 개별 주차장 센서 갱신시각이 아니라 "
    "응답 루트 dateTime입니다."
)

DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_FRESH_FOR = timedelta(minutes=10)
KST = timezone(timedelta(hours=9), name="KST")
SUCCESS_RESULT_CODES = {"00", "0000"}

HttpGet = Callable[..., Any]


class ParkingLiveError(RuntimeError):
    """실시간 주차 데이터 처리의 기본 예외입니다."""


class ParkingLiveConfigurationError(ParkingLiveError):
    """인증키나 timeout 등 호출 설정이 올바르지 않습니다."""


class ParkingLiveRequestError(ParkingLiveError):
    """원격 주차 데이터 요청에 실패했습니다."""


class ParkingLiveResponseError(ParkingLiveError):
    """주차 API가 오류 또는 해석할 수 없는 응답을 반환했습니다."""


def parking_congestion_level(score: float) -> str:
    """프로젝트의 기존 4단계 기준으로 점유율 점수를 분류합니다."""
    if score <= 30:
        return "여유"
    if score <= 60:
        return "보통"
    if score <= 80:
        return "혼잡"
    return "매우 혼잡"


def _positive_timeout(timeout: object) -> float:
    if isinstance(timeout, bool):
        raise ParkingLiveConfigurationError(
            "timeout은 0보다 큰 숫자여야 합니다."
        )
    try:
        normalized = float(timeout)
    except (TypeError, ValueError):
        raise ParkingLiveConfigurationError(
            "timeout은 0보다 큰 숫자여야 합니다."
        ) from None
    if not math.isfinite(normalized) or normalized <= 0:
        raise ParkingLiveConfigurationError(
            "timeout은 0보다 큰 숫자여야 합니다."
        )
    return normalized


def _non_negative_count(value: object) -> int | None:
    """문자열로 전달되는 주차 면수를 손실 없이 정수로 변환합니다."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if not number.is_finite() or number < 0 or number != number.to_integral():
        return None
    return int(number)


def _coordinate(value: object, *, latitude: bool) -> float | None:
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        return None
    limit = 90 if latitude else 180
    if not math.isfinite(coordinate) or not -limit <= coordinate <= limit:
        return None
    return round(coordinate, 7)


def _parse_timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        parsed = None

    if parsed is None:
        for pattern in (
            "%Y%m%d%H%M%S",
            "%Y%m%d %H%M%S",
            "%Y/%m/%d %H:%M:%S",
        ):
            try:
                parsed = datetime.strptime(text, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=KST)
    return parsed.astimezone(KST)


def _normalized_now(now: datetime | None) -> datetime:
    current = now or datetime.now(tz=KST)
    if current.tzinfo is None:
        return current.replace(tzinfo=KST)
    return current.astimezone(KST)


def _freshness(
    updated_at: datetime | None,
    *,
    now: datetime,
    fresh_for: timedelta,
) -> dict[str, object]:
    if updated_at is None:
        return {
            "updated_at": None,
            "age_seconds": None,
            "freshness": "unknown",
            "is_fresh": False,
        }

    raw_age = (now - updated_at).total_seconds()
    # 60초 이내의 미래 시각은 서버 간 시계 오차로 허용합니다.
    is_fresh = -60 <= raw_age <= fresh_for.total_seconds()
    return {
        "updated_at": updated_at.isoformat(),
        "age_seconds": max(0, round(raw_age)),
        "freshness": "fresh" if is_fresh else "stale",
        "is_fresh": is_fresh,
    }


def _validate_fresh_for(fresh_for: timedelta) -> None:
    if not isinstance(fresh_for, timedelta) or fresh_for.total_seconds() < 0:
        raise ValueError("fresh_for는 0 이상의 timedelta여야 합니다.")


def _occupancy(
    *,
    occupied: int | None,
    available: int | None,
    capacity: int | None,
) -> tuple[int, int, int, float] | None:
    """가용한 세 필드로 점유·가용·총면과 0~100 점수를 계산합니다."""
    normalized_capacity = capacity
    if not normalized_capacity:
        if occupied is not None and available is not None:
            normalized_capacity = occupied + available
    if not normalized_capacity or normalized_capacity <= 0:
        return None

    normalized_occupied = occupied
    normalized_available = available
    if normalized_occupied is None and normalized_available is not None:
        normalized_occupied = normalized_capacity - normalized_available
    if normalized_available is None and normalized_occupied is not None:
        normalized_available = normalized_capacity - normalized_occupied
    if normalized_occupied is None or normalized_available is None:
        return None

    # 원천 시스템의 일시적 불일치는 점수에서만 안전하게 보정합니다.
    bounded_occupied = min(normalized_capacity, max(0, normalized_occupied))
    bounded_available = min(normalized_capacity, max(0, normalized_available))
    score = round(100 * bounded_occupied / normalized_capacity, 1)
    score = min(100.0, max(0.0, score))
    return (
        bounded_occupied,
        bounded_available,
        normalized_capacity,
        score,
    )


def _response_parts(payload: object) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(payload, dict):
        return {}, {}
    response = payload.get("response")
    container = response if isinstance(response, dict) else payload
    header = container.get("header")
    body = container.get("body")
    return (
        header if isinstance(header, dict) else {},
        body if isinstance(body, dict) else {},
    )


def _api_result_error(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return "응답이 JSON 객체가 아닙니다."
    header, _ = _response_parts(payload)
    code = header.get("resultCode") or payload.get("resultCode")
    if code is None or str(code).strip() in SUCCESS_RESULT_CODES:
        return None
    message = (
        header.get("resultMsg")
        or payload.get("resultMsg")
        or "알 수 없는 API 오류"
    )
    return f"resultCode={str(code).strip()}: {message}"


def _items_from_official_response(payload: object) -> list[dict[str, Any]]:
    error = _api_result_error(payload)
    if error:
        return []
    _, body = _response_parts(payload)
    items_container = body.get("items")
    if not isinstance(items_container, dict):
        return []
    items = items_container.get("item")
    if isinstance(items, dict):
        return [items]
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def _normalize_official_item(
    item: dict[str, Any],
    *,
    now: datetime,
    fresh_for: timedelta,
) -> dict[str, Any] | None:
    parking_id = str(item.get("parkgcd") or "").strip()
    parking_name = str(item.get("parknm") or "").strip()
    if not parking_id and not parking_name:
        return None

    occupancy = _occupancy(
        occupied=_non_negative_count(item.get("parkingcnt")),
        available=_non_negative_count(item.get("curravacnt")),
        capacity=_non_negative_count(item.get("maxcnt")),
    )
    if occupancy is None:
        return None
    occupied, available, capacity, score = occupancy
    updated_at = _parse_timestamp(item.get("lastupdatetime"))

    return {
        "parking_id": parking_id or None,
        "parking_name": parking_name or None,
        "parking_count": occupied,
        "available_count": available,
        "max_count": capacity,
        "occupancy_score": score,
        "congestion_level": parking_congestion_level(score),
        **_freshness(updated_at, now=now, fresh_for=fresh_for),
        "source": OFFICIAL_SOURCE,
        "source_url": OFFICIAL_DATASET_URL,
    }


def parse_official_parking_response(
    payload: object,
    *,
    now: datetime | None = None,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
) -> list[dict[str, Any]]:
    """ParkingInfoService_v2 응답을 안전한 공통 구조로 변환합니다."""
    _validate_fresh_for(fresh_for)
    current = _normalized_now(now)
    normalized = []
    for item in _items_from_official_response(payload):
        parking = _normalize_official_item(
            item,
            now=current,
            fresh_for=fresh_for,
        )
        if parking is not None:
            normalized.append(parking)
    return normalized


def _decode_response(response: Any, *, source: str) -> dict[str, Any]:
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        suffix = f" (HTTP {status})" if status is not None else ""
        raise ParkingLiveRequestError(
            f"{source} 요청에 실패했습니다{suffix}."
        ) from None
    try:
        payload = response.json()
    except (TypeError, ValueError):
        raise ParkingLiveResponseError(
            f"{source}가 JSON이 아닌 응답을 반환했습니다."
        ) from None
    if not isinstance(payload, dict):
        raise ParkingLiveResponseError(
            f"{source} 응답이 JSON 객체가 아닙니다."
        )
    return payload


def request_official_parking_info(
    service_key: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    http_get: HttpGet | None = None,
    page_no: int = 1,
    num_of_rows: int = 100,
) -> dict[str, Any]:
    """공식 API 원문을 요청하며 실패 시 비밀값 없는 명확한 예외를 냅니다."""
    key = str(service_key or "").strip()
    if not key:
        raise ParkingLiveConfigurationError(
            "ParkingInfoService_v2 service_key가 필요합니다."
        )
    normalized_timeout = _positive_timeout(timeout)
    if page_no < 1 or num_of_rows < 1:
        raise ParkingLiveConfigurationError(
            "page_no와 num_of_rows는 1 이상이어야 합니다."
        )
    requester = http_get or requests.get
    try:
        response = requester(
            OFFICIAL_API_URL,
            params={
                "serviceKey": key,
                "pageNo": page_no,
                "numOfRows": num_of_rows,
                "resultType": "json",
            },
            timeout=normalized_timeout,
        )
    except requests.RequestException as exc:
        raise ParkingLiveRequestError(
            "ParkingInfoService_v2 요청에 실패했습니다 "
            f"({type(exc).__name__})."
        ) from None

    payload = _decode_response(response, source="ParkingInfoService_v2")
    error = _api_result_error(payload)
    if error:
        raise ParkingLiveResponseError(
            f"ParkingInfoService_v2 오류: {error}"
        )
    header, body = _response_parts(payload)
    if not header or not body:
        raise ParkingLiveResponseError(
            "ParkingInfoService_v2 응답에 header/body가 없습니다."
        )
    return payload


def fetch_official_live_parking(
    service_key: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    now: datetime | None = None,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
    strict: bool = False,
    http_get: HttpGet | None = None,
) -> list[dict[str, Any]]:
    """공식 실시간 주차 목록을 반환합니다.

    기본값은 서비스 장애 시 빈 목록입니다. ``strict=True``이면 설정,
    네트워크, HTTP, JSON 및 API 오류를 ``ParkingLiveError``로 전달합니다.
    """
    try:
        page_no = 1
        page_size = 100
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        while True:
            payload = request_official_parking_info(
                service_key,
                timeout=timeout,
                http_get=http_get,
                page_no=page_no,
                num_of_rows=page_size,
            )
            raw_items = _items_from_official_response(payload)
            page_records = parse_official_parking_response(
                payload,
                now=now,
                fresh_for=fresh_for,
            )
            added_count = 0
            for record in page_records:
                parking_id = str(record.get("parking_id") or "").strip()
                if parking_id and parking_id in seen_ids:
                    continue
                if parking_id:
                    seen_ids.add(parking_id)
                records.append(record)
                added_count += 1

            _, body = _response_parts(payload)
            try:
                total_count = int(body.get("totalCount"))
            except (TypeError, ValueError):
                total_count = None
            if (
                not raw_items
                or (
                    total_count is not None
                    and page_no * page_size >= total_count
                )
                or (
                    total_count is None
                    and (
                        len(raw_items) < page_size
                        or added_count == 0
                    )
                )
            ):
                return records
            page_no += 1
    except (ParkingLiveError, ValueError):
        if strict:
            raise
        return []


def _portal_items(payload: object) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    if payload.get("result") is False:
        return []
    data = payload.get("data")
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def _normalize_portal_item(
    item: dict[str, Any],
    *,
    response_timestamp: datetime | None,
    now: datetime,
    fresh_for: timedelta,
) -> dict[str, Any] | None:
    parking_id = str(item.get("parkingId") or "").strip()
    parking_name = str(item.get("parkingName") or "").strip()
    if not parking_id and not parking_name:
        return None

    capacity = _non_negative_count(item.get("cellCount"))
    available = _non_negative_count(item.get("parkCount"))
    occupancy = _occupancy(
        occupied=None,
        available=available,
        capacity=capacity,
    )
    if occupancy is None:
        return None
    occupied, available, capacity, score = occupancy

    normalized = {
        "parking_id": parking_id or None,
        "parking_name": parking_name or None,
        "parking_count": occupied,
        "available_count": available,
        "max_count": capacity,
        "occupancy_score": score,
        "congestion_level": parking_congestion_level(score),
        **_freshness(
            response_timestamp,
            now=now,
            fresh_for=fresh_for,
        ),
        "source": PUBLIC_PORTAL_SOURCE,
        "source_url": PUBLIC_PORTAL_URL,
        "source_note": PUBLIC_PORTAL_NOTE,
    }
    latitude = _coordinate(item.get("lat"), latitude=True)
    longitude = _coordinate(item.get("lng"), latitude=False)
    if latitude is not None and longitude is not None:
        normalized["latitude"] = latitude
        normalized["longitude"] = longitude

    address_parts = [
        str(item.get(field) or "").strip()
        for field in ("addr", "addrDetail")
    ]
    address = " ".join(part for part in address_parts if part)
    if address:
        normalized["address"] = address
    return normalized


def parse_public_portal_response(
    payload: object,
    *,
    now: datetime | None = None,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
) -> list[dict[str, Any]]:
    """통합주차포털 공개 응답을 비계약 fallback 구조로 변환합니다."""
    _validate_fresh_for(fresh_for)
    current = _normalized_now(now)
    root_timestamp = (
        _parse_timestamp(payload.get("dateTime"))
        if isinstance(payload, dict)
        else None
    )
    normalized = []
    for item in _portal_items(payload):
        parking = _normalize_portal_item(
            item,
            response_timestamp=root_timestamp,
            now=current,
            fresh_for=fresh_for,
        )
        if parking is not None:
            normalized.append(parking)
    return normalized


def request_public_portal_parking_info(
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    http_get: HttpGet | None = None,
) -> dict[str, Any]:
    """통합주차포털 공개 응답을 요청합니다.

    이 endpoint는 문서화된 공공 OpenAPI가 아니므로 운영 계약으로
    간주해서는 안 됩니다.
    """
    normalized_timeout = _positive_timeout(timeout)
    requester = http_get or requests.get
    try:
        response = requester(
            PUBLIC_PORTAL_API_URL,
            timeout=normalized_timeout,
        )
    except requests.RequestException as exc:
        raise ParkingLiveRequestError(
            "부산시설공단 공개 주차포털 요청에 실패했습니다 "
            f"({type(exc).__name__})."
        ) from None

    payload = _decode_response(
        response,
        source="부산시설공단 공개 주차포털",
    )
    if payload.get("result") is False:
        message = payload.get("message") or "알 수 없는 포털 오류"
        raise ParkingLiveResponseError(
            f"부산시설공단 공개 주차포털 오류: {message}"
        )
    if not isinstance(payload.get("data"), (dict, list)):
        raise ParkingLiveResponseError(
            "부산시설공단 공개 주차포털 응답에 data 목록이 없습니다."
        )
    return payload


def fetch_public_portal_live_parking(
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    now: datetime | None = None,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
    strict: bool = False,
    http_get: HttpGet | None = None,
) -> list[dict[str, Any]]:
    """비계약 공개 포털 fallback을 조회합니다."""
    try:
        payload = request_public_portal_parking_info(
            timeout=timeout,
            http_get=http_get,
        )
        return parse_public_portal_response(
            payload,
            now=now,
            fresh_for=fresh_for,
        )
    except (ParkingLiveError, ValueError):
        if strict:
            raise
        return []


def fetch_best_effort_live_parking(
    service_key: str = "",
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    now: datetime | None = None,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
    strict: bool = False,
    official_http_get: HttpGet | None = None,
    portal_http_get: HttpGet | None = None,
) -> list[dict[str, Any]]:
    """공식 API를 우선하고 결과가 없으면 공개 포털을 시도합니다."""
    errors: list[ParkingLiveError | ValueError] = []
    if str(service_key or "").strip():
        try:
            official = fetch_official_live_parking(
                service_key,
                timeout=timeout,
                now=now,
                fresh_for=fresh_for,
                strict=True,
                http_get=official_http_get,
            )
            if official:
                return official
        except (ParkingLiveError, ValueError) as exc:
            errors.append(exc)

    try:
        return fetch_public_portal_live_parking(
            timeout=timeout,
            now=now,
            fresh_for=fresh_for,
            strict=True,
            http_get=portal_http_get,
        )
    except (ParkingLiveError, ValueError) as exc:
        errors.append(exc)
        if strict:
            detail = "; ".join(str(error) for error in errors)
            raise ParkingLiveError(
                f"공식 API와 공개 포털 fallback을 모두 사용할 수 없습니다: "
                f"{detail}"
            ) from None
        return []
