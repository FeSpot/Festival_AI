"""한국관광공사 OpenAPI 수집 코드.

축제/공연 일정은 TourAPI의 eventstartdate/eventenddate(YYYYMMDD)를 받아
예측 모델에서 쓰는 start_date/end_date/days 형식으로 함께 저장합니다.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    from .config import (
        MOBILE_APP,
        MOBILE_OS,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from .features import format_tourapi_date, normalize_festival_period
except ImportError:
    from config import (
        MOBILE_APP,
        MOBILE_OS,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
        TOUR_API_KEY,
    )
    from features import format_tourapi_date, normalize_festival_period


TOUR_API_BASE_URL = "https://apis.data.go.kr/B551011/KorService2"


def request_tourapi(operation: str, params: dict[str, Any]) -> dict[str, Any]:
    """한국관광공사 OpenAPI를 JSON으로 호출합니다."""
    if not TOUR_API_KEY or TOUR_API_KEY.startswith("여기에"):
        raise ValueError(".env 파일에 TOUR_API_KEY를 먼저 입력하세요.")

    url = f"{TOUR_API_BASE_URL}/{operation}"
    default_params = {
        "serviceKey": TOUR_API_KEY,
        "MobileOS": MOBILE_OS,
        "MobileApp": MOBILE_APP,
        "_type": "json",
    }
    try:
        response = requests.get(url, params={**default_params, **params}, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        status_text = f" status={status_code}" if status_code else ""
        raise RuntimeError(
            f"TourAPI request failed for {operation}{status_text} "
            f"({type(exc).__name__}). Check network access and TOUR_API_KEY."
        ) from None
    except ValueError:
        raise RuntimeError(
            f"TourAPI returned a non-JSON response for {operation}."
        ) from None

    header = data.get("response", {}).get("header", {})
    result_code = header.get("resultCode") or data.get("resultCode")
    if result_code and result_code != "0000":
        result_msg = header.get("resultMsg") or data.get("resultMsg") or "Unknown error"
        raise RuntimeError(
            f"TourAPI returned resultCode={result_code} for {operation}: {result_msg}"
        )

    return data


def _extract_items(data: dict[str, Any]) -> list[dict[str, Any]]:
    items_container = data.get("response", {}).get("body", {}).get("items", {})
    if not isinstance(items_container, dict):
        return []
    items = items_container.get("item", [])
    if isinstance(items, dict):
        return [items]
    if isinstance(items, list):
        return items
    return []


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value) or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _festival_id(item: dict[str, Any]) -> str:
    content_id = str(item.get("contentid") or "").strip()
    if content_id:
        return f"tourapi_{content_id}"
    title = str(item.get("title") or "festival").strip().lower().replace(" ", "_")
    return f"tourapi_{title}"


def tourapi_festival_to_master_row(
    item: dict[str, Any],
    *,
    default_start_hour: int = 8,
    default_end_hour: int = 24,
    default_expected_total_visitors: int = 50000,
    default_main_event_hour: int = 19,
    default_temperature: float = 28,
    default_rain_mm: float = 0,
) -> dict[str, Any]:
    """TourAPI 행사 item을 festival_master.csv 행으로 변환합니다."""
    period = normalize_festival_period(
        {
            "eventstartdate": item.get("eventstartdate"),
            "eventenddate": item.get("eventenddate"),
        }
    )

    return {
        "festival_id": _festival_id(item),
        "content_id": item.get("contentid"),
        "festival_name": item.get("title"),
        "eventstartdate": item.get("eventstartdate"),
        "eventenddate": item.get("eventenddate"),
        "start_date": period["start_date"],
        "end_date": period["end_date"],
        "days": int(period["days"]),
        "start_hour": default_start_hour,
        "end_hour": default_end_hour,
        "map_x": _to_float(item.get("mapx")),
        "map_y": _to_float(item.get("mapy")),
        "expected_total_visitors": default_expected_total_visitors,
        "main_event_hour": default_main_event_hour,
        "temperature": default_temperature,
        "rain_mm": default_rain_mm,
        "addr": item.get("addr1"),
        "tel": item.get("tel"),
        "first_image": item.get("firstimage"),
    }


def search_festivals(
    event_start_date: str,
    event_end_date: str | None = None,
    *,
    area_code: int | None = None,
    sigungu_code: int | None = None,
    num_of_rows: int = 100,
    max_pages: int = 1,
) -> pd.DataFrame:
    """행사/축제 목록을 TourAPI에서 조회합니다.

    event_start_date/event_end_date는 TourAPI 요청 형식인 YYYYMMDD를 사용합니다.
    YYYY-MM-DD로 넘겨도 내부에서 YYYYMMDD로 변환합니다.
    """
    rows: list[dict[str, Any]] = []

    for page_no in range(1, max_pages + 1):
        params: dict[str, Any] = {
            "numOfRows": num_of_rows,
            "pageNo": page_no,
            "arrange": "A",
            "eventStartDate": format_tourapi_date(
                event_start_date, "event_start_date"
            ),
        }
        if event_end_date:
            params["eventEndDate"] = format_tourapi_date(
                event_end_date, "event_end_date"
            )
        if area_code is not None:
            params["areaCode"] = area_code
        if sigungu_code is not None:
            params["sigunguCode"] = sigungu_code

        data = request_tourapi("searchFestival2", params)
        items = _extract_items(data)
        rows.extend(tourapi_festival_to_master_row(item) for item in items)

        total_count = (
            data.get("response", {}).get("body", {}).get("totalCount") or len(rows)
        )
        if page_no * num_of_rows >= int(total_count):
            break

    return pd.DataFrame(rows)


def keep_supported_festivals(festivals: pd.DataFrame) -> pd.DataFrame:
    """TourAPI 결과에서 모델이 지원하는 세 축제만 정규화해 반환합니다."""
    if festivals.empty or "festival_name" not in festivals.columns:
        return festivals.iloc[0:0].copy()

    result_rows = []
    for festival_id, canonical_name in SUPPORTED_FESTIVALS.items():
        matched = festivals[
            festivals["festival_name"]
            .fillna("")
            .astype(str)
            .str.contains(canonical_name, regex=False)
        ]
        if matched.empty:
            continue
        row = matched.iloc[0].copy()
        row["festival_id"] = festival_id
        row["festival_name"] = canonical_name
        result_rows.append(row)

    if not result_rows:
        return festivals.iloc[0:0].copy()
    return pd.DataFrame(result_rows).reset_index(drop=True)


def save_festivals_from_tourapi(
    event_start_date: str | None = None,
    event_end_date: str | None = None,
    *,
    area_code: int | None = None,
    sigungu_code: int | None = None,
    output_path: Path | None = None,
) -> None:
    """TourAPI 행사/축제 데이터를 data/raw/festival_master.csv에 저장합니다."""
    event_start_date = event_start_date or date.today().strftime("%Y%m%d")
    output_path = output_path or RAW_DIR / "festival_master.csv"

    festivals = search_festivals(
        event_start_date=event_start_date,
        event_end_date=event_end_date,
        area_code=area_code,
        sigungu_code=sigungu_code,
    )
    festivals = keep_supported_festivals(festivals)
    if festivals.empty:
        supported_names = ", ".join(SUPPORTED_FESTIVALS.values())
        raise ValueError(
            "TourAPI 결과에서 지원 축제를 찾지 못했습니다. "
            f"지원 축제: {supported_names}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    festivals.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"축제 데이터 저장 완료: {output_path}")


def get_location_based_places(
    map_x: float,
    map_y: float,
    radius: int = 1000,
    content_type_id: int | None = None,
    num_of_rows: int = 100,
) -> pd.DataFrame:
    """축제장 주변 반경 내 관광정보를 가져옵니다."""
    if num_of_rows < 1:
        raise ValueError("num_of_rows는 1 이상이어야 합니다.")

    rows = []
    seen_content_ids: set[str] = set()
    page_no = 1
    while True:
        params: dict[str, Any] = {
            "numOfRows": num_of_rows,
            "pageNo": page_no,
            "arrange": "E",
            "mapX": map_x,
            "mapY": map_y,
            "radius": radius,
        }
        if content_type_id is not None:
            params["contentTypeId"] = content_type_id

        data = request_tourapi("locationBasedList2", params)
        items = _extract_items(data)
        added_count = 0
        for item in items:
            content_id = str(item.get("contentid") or "").strip()
            if content_id and content_id in seen_content_ids:
                continue
            if content_id:
                seen_content_ids.add(content_id)
            rows.append(
                {
                    "content_id": item.get("contentid"),
                    "place_name": item.get("title"),
                    "category": item.get("contenttypeid"),
                    "addr": item.get("addr1"),
                    "map_x": item.get("mapx"),
                    "map_y": item.get("mapy"),
                    "distance_m": item.get("dist"),
                    "first_image": item.get("firstimage"),
                }
            )
            added_count += 1

        body = data.get("response", {}).get("body", {})
        total_count = body.get("totalCount") if isinstance(body, dict) else None
        try:
            total_count = int(total_count)
        except (TypeError, ValueError):
            total_count = None

        if (
            not items
            or (
                total_count is not None
                and page_no * num_of_rows >= total_count
            )
            or (
                total_count is None
                and (len(items) < num_of_rows or added_count == 0)
            )
        ):
            break
        page_no += 1
    return pd.DataFrame(rows)


def save_nearby_places_for_festivals() -> None:
    """data/raw/festival_master.csv에 있는 축제별 주변 1km 장소를 저장합니다."""
    festival_path = RAW_DIR / "festival_master.csv"
    festivals = pd.read_csv(festival_path)

    output_dir = RAW_DIR / "nearby_places"
    output_dir.mkdir(parents=True, exist_ok=True)

    for _, row in festivals.iterrows():
        df = get_location_based_places(
            map_x=float(row["map_x"]),
            map_y=float(row["map_y"]),
            radius=1000,
            num_of_rows=100,
        )
        output_path = output_dir / f"{row['festival_id']}_nearby_1km.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"주변 장소 저장 완료: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="한국관광공사 TourAPI 데이터 수집")
    parser.add_argument(
        "--mode",
        choices=["festivals", "nearby"],
        default="festivals",
        help="festivals: 축제 일정 수집, nearby: festival_master 기준 주변 장소 수집",
    )
    parser.add_argument(
        "--event-start-date",
        default=date.today().strftime("%Y%m%d"),
        help="TourAPI 행사 시작일. 예: 20260801",
    )
    parser.add_argument(
        "--event-end-date",
        default=None,
        help="TourAPI 행사 종료일. 예: 20261231",
    )
    parser.add_argument("--area-code", type=int, default=None, help="지역 코드. 부산은 6")
    parser.add_argument("--sigungu-code", type=int, default=None, help="시군구 코드")

    args = parser.parse_args()
    if args.mode == "festivals":
        save_festivals_from_tourapi(
            event_start_date=args.event_start_date,
            event_end_date=args.event_end_date,
            area_code=args.area_code,
            sigungu_code=args.sigungu_code,
        )
    else:
        save_nearby_places_for_festivals()


if __name__ == "__main__":
    main()
