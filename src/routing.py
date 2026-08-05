"""Route distance and travel-time providers.

The default provider is deliberately self-contained: it calculates the exact
great-circle distance between WGS84 coordinates and estimates travel time from
the selected mode's average speed.  Optional providers can be registered
without changing the API layer.  The bundled Kakao Mobility provider is used
only when explicitly selected and always falls back to the coordinate provider
when the remote service is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Callable, Mapping, Protocol

import requests


EARTH_RADIUS_M = 6_371_008.8
DEFAULT_ROUTING_PROVIDER = "coordinate"
KAKAO_DIRECTIONS_URL = (
    "https://apis-navi.kakaomobility.com/v1/directions"
)

MODE_SPEED_KMH: dict[str, float] = {
    "walking": 4.5,
    "bicycle": 15.0,
    "public_transport": 18.0,
    "driving": 24.0,
}
MODE_ALIASES = {
    "walk": "walking",
    "foot": "walking",
    "bike": "bicycle",
    "cycling": "bicycle",
    "transit": "public_transport",
    "transport": "public_transport",
    "car": "driving",
    "drive": "driving",
}


class RoutingError(RuntimeError):
    """Raised when a routing provider cannot return a valid route."""


@dataclass(frozen=True)
class RoutePoint:
    """A named WGS84 point used as a route endpoint."""

    name: str
    longitude: float
    latitude: float
    purpose: str | None = None

    def as_dict(self) -> dict:
        result = {
            "name": self.name,
            "longitude": self.longitude,
            "latitude": self.latitude,
        }
        if self.purpose:
            result["purpose"] = self.purpose
        return result


@dataclass(frozen=True)
class RouteEstimate:
    """Normalized result returned by every route provider."""

    distance_m: float
    duration_seconds: int
    travel_mode: str
    provider: str
    route_source: str
    estimated: bool

    def as_dict(self, origin: RoutePoint, destination: RoutePoint) -> dict:
        return {
            "from": origin.as_dict(),
            "to": destination.as_dict(),
            "distance_m": round(float(self.distance_m), 1),
            "duration_seconds": int(self.duration_seconds),
            "duration_minutes": round(self.duration_seconds / 60, 1),
            "travel_mode": self.travel_mode,
            "provider": self.provider,
            "route_source": self.route_source,
            "estimated": self.estimated,
        }


class RoutingProvider(Protocol):
    """Interface implemented by local or external routing providers."""

    name: str

    def estimate(
        self,
        origin: RoutePoint,
        destination: RoutePoint,
        *,
        travel_mode: str,
    ) -> RouteEstimate:
        """Return one route segment between two points."""


def normalize_travel_mode(value: object) -> str:
    normalized = str(value or "walking").strip().lower()
    normalized = MODE_ALIASES.get(normalized, normalized)
    if normalized not in MODE_SPEED_KMH:
        supported = ", ".join(MODE_SPEED_KMH)
        raise ValueError(
            f"지원하지 않는 이동수단입니다: {value}. 지원값: {supported}"
        )
    return normalized


def _validated_coordinate(
    value: object,
    *,
    field: str,
    limit: float,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field}는 유효한 좌표여야 합니다.") from None
    if not math.isfinite(result) or not -limit <= result <= limit:
        raise ValueError(
            f"{field}는 {-limit:g}~{limit:g} 범위여야 합니다."
        )
    return result


def route_point_from_mapping(
    value: Mapping[str, object],
    *,
    default_name: str,
    purpose: str | None = None,
) -> RoutePoint | None:
    """Build a point from API-style longitude/latitude or map_x/map_y keys."""

    longitude = value.get("longitude", value.get("map_x"))
    latitude = value.get("latitude", value.get("map_y"))
    longitude_missing = longitude is None or str(longitude).strip() == ""
    latitude_missing = latitude is None or str(latitude).strip() == ""
    if longitude_missing and latitude_missing:
        return None
    if longitude_missing != latitude_missing:
        raise ValueError("동선 장소의 경도와 위도는 함께 제공해야 합니다.")
    return RoutePoint(
        name=str(value.get("place_name") or value.get("name") or default_name),
        longitude=_validated_coordinate(
            longitude,
            field="동선 장소 경도",
            limit=180,
        ),
        latitude=_validated_coordinate(
            latitude,
            field="동선 장소 위도",
            limit=90,
        ),
        purpose=purpose,
    )


def haversine_distance_m(origin: RoutePoint, destination: RoutePoint) -> float:
    """Return the WGS84 great-circle distance between two actual places."""

    latitude1 = math.radians(origin.latitude)
    latitude2 = math.radians(destination.latitude)
    delta_latitude = math.radians(destination.latitude - origin.latitude)
    delta_longitude = math.radians(
        destination.longitude - origin.longitude
    )
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude1)
        * math.cos(latitude2)
        * math.sin(delta_longitude / 2) ** 2
    )
    value = min(1.0, max(0.0, value))
    return EARTH_RADIUS_M * 2 * math.atan2(
        math.sqrt(value),
        math.sqrt(1 - value),
    )


class CoordinateRoutingProvider:
    """Offline routing based on coordinate distance and mode speed."""

    name = "coordinate"

    def estimate(
        self,
        origin: RoutePoint,
        destination: RoutePoint,
        *,
        travel_mode: str,
    ) -> RouteEstimate:
        mode = normalize_travel_mode(travel_mode)
        distance = haversine_distance_m(origin, destination)
        metres_per_second = MODE_SPEED_KMH[mode] / 3.6
        duration_seconds = round(distance / metres_per_second)
        return RouteEstimate(
            distance_m=distance,
            duration_seconds=max(0, duration_seconds),
            travel_mode=mode,
            provider=self.name,
            route_source="coordinate_haversine",
            estimated=True,
        )


class KakaoMobilityRoutingProvider:
    """Kakao Mobility car-directions provider for an individual segment."""

    name = "kakao"

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 3.0,
        request_get: Callable[..., object] = requests.get,
    ) -> None:
        if not str(api_key).strip():
            raise RoutingError("카카오모빌리티 REST API 키가 없습니다.")
        self.api_key = str(api_key).strip()
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.request_get = request_get

    def estimate(
        self,
        origin: RoutePoint,
        destination: RoutePoint,
        *,
        travel_mode: str,
    ) -> RouteEstimate:
        mode = normalize_travel_mode(travel_mode)
        if mode != "driving":
            raise RoutingError(
                "카카오모빌리티 자동차 길찾기는 driving만 지원합니다."
            )
        try:
            response = self.request_get(
                KAKAO_DIRECTIONS_URL,
                headers={"Authorization": f"KakaoAK {self.api_key}"},
                params={
                    "origin": f"{origin.longitude},{origin.latitude}",
                    "destination": (
                        f"{destination.longitude},{destination.latitude}"
                    ),
                    "priority": "RECOMMEND",
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            routes = payload.get("routes") or []
            if not routes:
                raise RoutingError("카카오모빌리티 길찾기 결과가 없습니다.")
            summary = routes[0].get("summary") or {}
            distance = float(summary["distance"])
            duration = int(round(float(summary["duration"])))
            if (
                not math.isfinite(distance)
                or distance < 0
                or duration < 0
            ):
                raise ValueError("invalid route summary")
        except RoutingError:
            raise
        except (KeyError, TypeError, ValueError, requests.RequestException) as exc:
            raise RoutingError(
                "카카오모빌리티 길찾기 응답을 사용할 수 없습니다."
            ) from exc

        return RouteEstimate(
            distance_m=distance,
            duration_seconds=duration,
            travel_mode=mode,
            provider=self.name,
            route_source="kakao_mobility_directions",
            estimated=False,
        )


ProviderFactory = Callable[[], RoutingProvider]
_PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    DEFAULT_ROUTING_PROVIDER: CoordinateRoutingProvider,
}


def register_routing_provider(
    name: str,
    factory: ProviderFactory,
    *,
    replace: bool = False,
) -> None:
    """Register a provider factory for an application-specific integration."""

    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError("라우팅 provider 이름이 필요합니다.")
    if normalized in _PROVIDER_FACTORIES and not replace:
        raise ValueError(f"이미 등록된 라우팅 provider입니다: {normalized}")
    _PROVIDER_FACTORIES[normalized] = factory


def configured_provider_name() -> str:
    return (
        os.getenv("ROUTING_PROVIDER", DEFAULT_ROUTING_PROVIDER).strip().lower()
        or DEFAULT_ROUTING_PROVIDER
    )


def _environment_timeout_seconds() -> float:
    raw_value = os.getenv("ROUTING_API_TIMEOUT_SECONDS", "3")
    try:
        return max(0.1, float(raw_value))
    except ValueError:
        return 3.0


def get_routing_provider(name: str | None = None) -> RoutingProvider:
    normalized = str(name or configured_provider_name()).strip().lower()
    if normalized == "kakao":
        api_key = (
            os.getenv("KAKAO_MOBILITY_REST_API_KEY", "").strip()
            or os.getenv("KAKAO_REST_API_KEY", "").strip()
        )
        return KakaoMobilityRoutingProvider(
            api_key,
            timeout_seconds=_environment_timeout_seconds(),
        )
    factory = _PROVIDER_FACTORIES.get(normalized)
    if factory is None:
        raise RoutingError(f"등록되지 않은 라우팅 provider입니다: {normalized}")
    return factory()


def estimate_route_segment(
    origin: RoutePoint,
    destination: RoutePoint,
    *,
    travel_mode: str = "walking",
    provider: RoutingProvider | None = None,
) -> dict:
    """Estimate one segment, with a deterministic coordinate fallback."""

    requested_name = (
        str(getattr(provider, "name", "")).strip().lower()
        if provider is not None
        else configured_provider_name()
    )
    fallback_reason: str | None = None
    try:
        selected = provider or get_routing_provider(requested_name)
        estimate = selected.estimate(
            origin,
            destination,
            travel_mode=travel_mode,
        )
    except Exception as exc:
        if requested_name == DEFAULT_ROUTING_PROVIDER:
            raise
        fallback_reason = type(exc).__name__
        estimate = CoordinateRoutingProvider().estimate(
            origin,
            destination,
            travel_mode=travel_mode,
        )

    result = estimate.as_dict(origin, destination)
    result["requested_provider"] = requested_name
    result["fallback_used"] = fallback_reason is not None
    if fallback_reason is not None:
        result["route_source"] = "coordinate_haversine_fallback"
        result["fallback_reason"] = fallback_reason
    return result
