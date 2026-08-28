"""신선한 실시간 주차 관측값을 장기 학습용 CSV로 축적합니다.

이 모듈은 과거 값을 추정해서 만들지 않습니다. ``parking_live``가 반환한
관측값 중 갱신 시각이 있고 신선하다고 판정된 값만 저장합니다.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

from src.parking_live import (
    DEFAULT_FRESH_FOR,
    DEFAULT_TIMEOUT_SECONDS,
    KST,
    OFFICIAL_SOURCE,
    PUBLIC_PORTAL_SOURCE,
    ParkingLiveError,
    fetch_best_effort_live_parking,
    parking_congestion_level,
)


DEFAULT_OUTPUT_PATH = Path(
    "data/raw/parking_history/parking_occupancy_snapshots.csv"
)

SNAPSHOT_COLUMNS = [
    "parking_id",
    "parking_name",
    "updated_at",
    "collected_at",
    "measurement_type",
    "reliability",
    "source",
    "source_url",
    "source_note",
    "parking_count",
    "available_count",
    "max_count",
    "occupancy_score",
    "congestion_level",
    "latitude",
    "longitude",
    "address",
    "age_seconds",
    "freshness",
    "is_fresh",
]

SOURCE_RELIABILITY = {
    OFFICIAL_SOURCE: "high",
    # 공단 공개 웹 화면의 실제 관측값이지만, 문서화된 OpenAPI보다
    # endpoint 지속성에 대한 보장이 약합니다.
    PUBLIC_PORTAL_SOURCE: "medium",
}

LiveFetcher = Callable[..., list[dict[str, Any]]]


@dataclass(frozen=True)
class CollectionSummary:
    """한 번의 CSV 축적 결과입니다."""

    output_path: Path
    received: int
    appended: int
    skipped_stale: int
    skipped_invalid: int
    skipped_duplicate: int


def _aware_kst(value: datetime | None) -> datetime:
    current = value or datetime.now(tz=KST)
    if current.tzinfo is None:
        return current.replace(tzinfo=KST)
    return current.astimezone(KST)


def _timestamp(value: object, *, field: str) -> str:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"{field}가 없습니다.")
        normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            raise ValueError(f"{field}가 ISO 8601 시각이 아닙니다.") from None
    if parsed.tzinfo is None:
        raise ValueError(f"{field}에 시간대가 없습니다.")
    return parsed.astimezone(KST).isoformat()


def _non_negative_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field}가 정수가 아닙니다.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field}가 정수가 아닙니다.") from None
    if (
        not math.isfinite(number)
        or number < 0
        or not number.is_integer()
    ):
        raise ValueError(f"{field}가 0 이상의 정수가 아닙니다.")
    return int(number)


def _score(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("occupancy_score가 숫자가 아닙니다.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("occupancy_score가 숫자가 아닙니다.") from None
    if not math.isfinite(number) or not 0 <= number <= 100:
        raise ValueError("occupancy_score가 0~100 범위를 벗어났습니다.")
    return round(number, 1)


def _coordinate(value: object, *, latitude: bool) -> float | str:
    if value is None or str(value).strip() == "":
        return ""
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        raise ValueError("좌표가 숫자가 아닙니다.") from None
    limit = 90 if latitude else 180
    if not math.isfinite(coordinate) or not -limit <= coordinate <= limit:
        raise ValueError("좌표가 유효 범위를 벗어났습니다.")
    return round(coordinate, 7)


def normalize_fresh_snapshot(
    record: dict[str, Any],
    *,
    collected_at: datetime | None = None,
) -> dict[str, Any]:
    """실시간 관측 한 건을 검증하고 고정 CSV 스키마로 변환합니다.

    오래됐거나 갱신 시각이 없는 값은 호출자가 별도로 분류할 수 있도록
    ``ValueError``가 아니라 신선도 검사 전에 걸러야 합니다.
    """
    if not isinstance(record, dict):
        raise ValueError("주차 관측값이 객체가 아닙니다.")

    parking_id = str(record.get("parking_id") or "").strip()
    source = str(record.get("source") or "").strip()
    if not parking_id:
        raise ValueError("parking_id가 없습니다.")
    if not source:
        raise ValueError("source가 없습니다.")

    parking_count = _non_negative_integer(
        record.get("parking_count"),
        field="parking_count",
    )
    available_count = _non_negative_integer(
        record.get("available_count"),
        field="available_count",
    )
    max_count = _non_negative_integer(record.get("max_count"), field="max_count")
    if max_count <= 0:
        raise ValueError("max_count는 1 이상이어야 합니다.")
    if parking_count > max_count or available_count > max_count:
        raise ValueError("점유 또는 가용 면수가 전체 면수보다 큽니다.")
    if parking_count + available_count != max_count:
        raise ValueError("점유 면수와 가용 면수의 합이 전체 면수와 다릅니다.")

    occupancy_score = _score(record.get("occupancy_score"))
    calculated_score = round(100 * parking_count / max_count, 1)
    if abs(occupancy_score - calculated_score) > 0.1:
        raise ValueError("occupancy_score와 점유 면수가 일치하지 않습니다.")

    latitude = _coordinate(record.get("latitude"), latitude=True)
    longitude = _coordinate(record.get("longitude"), latitude=False)
    if (latitude == "") != (longitude == ""):
        raise ValueError("위도와 경도는 함께 있어야 합니다.")

    age_seconds = _non_negative_integer(
        record.get("age_seconds"),
        field="age_seconds",
    )
    normalized = {
        "parking_id": parking_id,
        "parking_name": str(record.get("parking_name") or "").strip(),
        "updated_at": _timestamp(record.get("updated_at"), field="updated_at"),
        "collected_at": _timestamp(
            _aware_kst(collected_at),
            field="collected_at",
        ),
        "measurement_type": "live_parking_observation",
        "reliability": SOURCE_RELIABILITY.get(source, "low"),
        "source": source,
        "source_url": str(record.get("source_url") or "").strip(),
        "source_note": str(record.get("source_note") or "").strip(),
        "parking_count": parking_count,
        "available_count": available_count,
        "max_count": max_count,
        "occupancy_score": occupancy_score,
        "congestion_level": str(
            record.get("congestion_level")
            or parking_congestion_level(occupancy_score)
        ).strip(),
        "latitude": latitude,
        "longitude": longitude,
        "address": str(record.get("address") or "").strip(),
        "age_seconds": age_seconds,
        "freshness": "fresh",
        "is_fresh": True,
    }
    return normalized


def _existing_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or [])
        required = {"parking_id", "updated_at"}
        if not required.issubset(fieldnames):
            raise ValueError(
                f"기존 CSV에 필수 열이 없습니다: {sorted(required - fieldnames)}"
            )
        keys: set[tuple[str, str]] = set()
        for row in reader:
            parking_id = str(row.get("parking_id") or "").strip()
            updated_at = str(row.get("updated_at") or "").strip()
            if parking_id and updated_at:
                keys.add((parking_id, updated_at))
        return keys


def append_fresh_snapshots(
    records: Iterable[dict[str, Any]],
    *,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    collected_at: datetime | None = None,
) -> CollectionSummary:
    """신선하고 유효하며 아직 저장되지 않은 관측값만 CSV에 추가합니다."""
    path = Path(output_path)
    existing_keys = _existing_keys(path)
    batch_keys: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    received = 0
    stale = 0
    invalid = 0
    duplicates = 0

    for record in records:
        received += 1
        if (
            not isinstance(record, dict)
            or record.get("is_fresh") is not True
            or record.get("freshness") != "fresh"
        ):
            stale += 1
            continue
        try:
            row = normalize_fresh_snapshot(record, collected_at=collected_at)
        except ValueError:
            invalid += 1
            continue

        key = (str(row["parking_id"]), str(row["updated_at"]))
        if key in existing_keys or key in batch_keys:
            duplicates += 1
            continue
        batch_keys.add(key)
        rows.append(row)

    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not path.exists() or path.stat().st_size == 0
        encoding = "utf-8-sig" if needs_header else "utf-8"
        with path.open("a", encoding=encoding, newline="") as file:
            writer = csv.DictWriter(file, fieldnames=SNAPSHOT_COLUMNS)
            if needs_header:
                writer.writeheader()
            writer.writerows(rows)

    return CollectionSummary(
        output_path=path,
        received=received,
        appended=len(rows),
        skipped_stale=stale,
        skipped_invalid=invalid,
        skipped_duplicate=duplicates,
    )


def collect_parking_history(
    *,
    service_key: str = "",
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    fresh_for: timedelta = DEFAULT_FRESH_FOR,
    now: datetime | None = None,
    fetcher: LiveFetcher | None = None,
) -> CollectionSummary:
    """현재 주차 실측값을 가져와 한 번의 스냅샷으로 저장합니다."""
    current = _aware_kst(now)
    live_fetcher = fetcher or fetch_best_effort_live_parking
    records = live_fetcher(
        service_key,
        timeout=timeout,
        now=current,
        fresh_for=fresh_for,
        strict=True,
    )
    return append_fresh_snapshots(
        records,
        output_path=output_path,
        collected_at=current,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="신선한 부산 공영주차장 실시간 관측값을 CSV에 축적합니다."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"저장 경로 (기본: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="API 요청 제한 시간(초)",
    )
    parser.add_argument(
        "--fresh-minutes",
        type=float,
        default=DEFAULT_FRESH_FOR.total_seconds() / 60,
        help="저장할 수 있는 최대 관측값 나이(분)",
    )
    args = parser.parse_args()
    if args.fresh_minutes < 0:
        parser.error("--fresh-minutes는 0 이상이어야 합니다.")

    try:
        summary = collect_parking_history(
            service_key=os.getenv("PARKING_SERVICE_KEY", ""),
            output_path=args.output,
            timeout=args.timeout,
            fresh_for=timedelta(minutes=args.fresh_minutes),
        )
    except (ParkingLiveError, ValueError) as exc:
        parser.exit(1, f"주차 스냅샷 수집 실패: {exc}\n")

    print(
        "주차 스냅샷 수집 완료: "
        f"수신 {summary.received}건, "
        f"추가 {summary.appended}건, "
        f"오래됨 {summary.skipped_stale}건, "
        f"유효하지 않음 {summary.skipped_invalid}건, "
        f"중복 {summary.skipped_duplicate}건 "
        f"({summary.output_path})"
    )


if __name__ == "__main__":
    main()
