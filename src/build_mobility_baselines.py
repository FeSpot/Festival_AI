"""Build traceable mobility baselines from real Busan observations.

Bus counts are the published 2023-07-31 route/stop profile. Road counts come
from Busan's 2024 field traffic survey. Their observed hourly shapes are mapped
to festival periods and are never labelled as festival-day measurements.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

try:
    from .build_historical_training_data import (
        FESTIVAL_PERIODS,
        RAW_MOBILITY_DIR,
        daterange,
        parse_iso_date,
    )
except ImportError:
    from build_historical_training_data import (
        FESTIVAL_PERIODS,
        RAW_MOBILITY_DIR,
        daterange,
        parse_iso_date,
    )


BUS_SOURCE_URL = (
    "https://www.data.go.kr/cmm/cmm/fileDownload.do"
    "?atchFileId=FILE_000000002818223&fileDetailSn=1&insertDataPrcus=N"
)
ROAD_SOURCE_URL = (
    "https://www.busan.go.kr/comm/getFile"
    "?srvcId=BBSTY1&upperNo=1671093&fileTy=ATTACH&fileNo=2"
)
BUS_SOURCE_PAGE = "https://www.data.go.kr/data/15123610/fileData.do"
ROAD_SOURCE_PAGE = "https://www.busan.go.kr/depart/trafficcensus0101/1671093"

SOURCE_DIR = RAW_MOBILITY_DIR / "source"
BUS_SOURCE_PATH = SOURCE_DIR / "busan_bus_boarding_20230731.csv"
ROAD_SOURCE_PATH = SOURCE_DIR / "busan_traffic_2024.xlsx"
BUS_SELECTED_PATH = RAW_MOBILITY_DIR / "bus_source_selected.csv"
ROAD_SELECTED_PATH = RAW_MOBILITY_DIR / "road_source_selected.csv"
BUS_OUTPUT_PATH = RAW_MOBILITY_DIR / "bus.csv"
ROAD_OUTPUT_PATH = RAW_MOBILITY_DIR / "road.csv"
METADATA_PATH = RAW_MOBILITY_DIR / "source_metadata.csv"


@dataclass(frozen=True)
class BusFestivalMapping:
    stops: tuple[str, ...]


BUS_MAPPINGS = {
    "haeundae": BusFestivalMapping(
        stops=("해운대해수욕장", "해운대해수욕장입구", "동백섬입구"),
    ),
    "samnak": BusFestivalMapping(
        stops=("삼락생태공원", "삼락동", "삼락동주민센터", "서부시외버스터미널.사상역"),
    ),
    "centum": BusFestivalMapping(
        stops=("영화의전당", "센텀시티역.벡스코", "신세계센텀시티", "벡스코.시립미술관", "벡스코"),
    ),
}

ROAD_POINT_BY_PROFILE = {
    "haeundae": 91,  # Dongbaek intersection
    "samnak": 34,   # Riverside road near Gamjeon intersection
    "centum": 22,   # Centum City intersection
}

TIME_CELL_PATTERN = re.compile(r"^(\d{2})~\d{2}시$")
BUS_TIME_PATTERN = re.compile(r"^(오전|오후)(\d{1,2})시(00|30)분_(승차건수\(선탑_후탑\)|하차건수)$")


def download_if_missing(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        print(f"skip existing source: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"download source: {path.name}")
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    path.write_bytes(response.content)
    print(f"saved source: {path} ({path.stat().st_size:,} bytes)")


def bus_hour(column: str) -> int | None:
    match = BUS_TIME_PATTERN.match(column)
    if not match:
        return None
    period, hour_text, _, _ = match.groups()
    hour = int(hour_text) % 12
    return hour + 12 if period == "오후" else hour


def festival_dates_for_profile(festival_id: str, mobility_profile: str) -> list[str]:
    dates: list[str] = []
    for period in FESTIVAL_PERIODS[festival_id].values():
        if period.mobility_profile != mobility_profile:
            continue
        dates.extend(
            day.isoformat()
            for day in daterange(
                parse_iso_date(period.start_date),
                parse_iso_date(period.end_date),
            )
        )
    return dates


def build_bus_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(BUS_SOURCE_PATH, encoding="cp949", low_memory=False)
    selected_parts: list[pd.DataFrame] = []
    output_rows: list[dict[str, object]] = []

    for festival_id, periods_by_year in FESTIVAL_PERIODS.items():
        profile_names = sorted(
            {period.mobility_profile for period in periods_by_year.values() if period.mobility_profile}
        )
        for profile_name in profile_names:
            mapping = BUS_MAPPINGS[profile_name]
            selected = raw[raw["정류장명"].isin(mapping.stops)].copy()
            if selected.empty:
                raise ValueError(f"No mapped bus stops found for {festival_id} ({profile_name})")
            selected.insert(0, "festival_id", festival_id)
            selected.insert(1, "mobility_profile", profile_name)
            selected_parts.append(selected)

            hourly = {hour: 0.0 for hour in range(24)}
            for column in raw.columns:
                hour = bus_hour(str(column))
                if hour is not None:
                    hourly[hour] += pd.to_numeric(selected[column], errors="coerce").fillna(0).sum()

            for target_date in festival_dates_for_profile(festival_id, profile_name):
                for hour in range(8, 24):
                    output_rows.append(
                        {
                            "festival_id": festival_id,
                            "date": target_date,
                            "hour": hour,
                            "count": round(hourly[hour], 1),
                            "target_type": "festival",
                            "place_name": "",
                            "mobility_profile": profile_name,
                        }
                    )

    return pd.DataFrame(output_rows), pd.concat(selected_parts, ignore_index=True)


def extract_road_blocks(sheet: pd.DataFrame) -> list[dict[str, object]]:
    headers = sheet.index[sheet[2].astype(str).eq("가로명")].tolist()
    blocks: list[dict[str, object]] = []
    for position, start in enumerate(headers):
        end = headers[position + 1] if position + 1 < len(headers) else len(sheet)
        point_number = int(float(sheet.at[start, 0]))
        point_name = str(sheet.at[start, 14])
        block = sheet.iloc[start:end]
        descriptor = "|".join(str(value) for value in block.iloc[:2].stack().tolist())
        is_sunday = "일요일" in descriptor
        hourly = {hour: 0.0 for hour in range(24)}
        detail_rows: list[dict[str, object]] = []

        for row_index, row in block.iterrows():
            for column_index in range(len(row) - 1):
                match = TIME_CELL_PATTERN.match(str(row.iloc[column_index]).strip())
                if not match:
                    continue
                hour = int(match.group(1))
                count = pd.to_numeric(pd.Series([row.iloc[column_index + 1]]), errors="coerce").iloc[0]
                if pd.isna(count):
                    continue
                hourly[hour] += float(count)
                detail_rows.append(
                    {
                        "point_number": point_number,
                        "point_name": point_name,
                        "is_sunday_profile": int(is_sunday),
                        "source_row": int(row_index) + 1,
                        "hour": hour,
                        "count": float(count),
                    }
                )
        blocks.append(
            {
                "point_number": point_number,
                "point_name": point_name,
                "is_sunday": is_sunday,
                "hourly": hourly,
                "details": detail_rows,
            }
        )
    return blocks


def choose_road_block(blocks: list[dict[str, object]], point_number: int, sunday: bool) -> dict[str, object]:
    candidates = [block for block in blocks if block["point_number"] == point_number]
    if not candidates:
        raise ValueError(f"Road survey point {point_number} was not found")
    exact = [block for block in candidates if block["is_sunday"] == sunday]
    return exact[0] if exact else [block for block in candidates if not block["is_sunday"]][0]


def build_road_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    sheet = pd.read_excel(ROAD_SOURCE_PATH, sheet_name=0, header=None)
    blocks = extract_road_blocks(sheet)
    output_rows: list[dict[str, object]] = []
    selected_details: list[pd.DataFrame] = []

    for festival_id, periods_by_year in FESTIVAL_PERIODS.items():
        profile_names = sorted(
            {period.mobility_profile for period in periods_by_year.values() if period.mobility_profile}
        )
        for profile_name in profile_names:
            point_number = ROAD_POINT_BY_PROFILE[profile_name]
            for target_date in festival_dates_for_profile(festival_id, profile_name):
                sunday = pd.Timestamp(target_date).dayofweek == 6
                block = choose_road_block(blocks, point_number, sunday)
                detail = pd.DataFrame(block["details"])
                if not detail.empty:
                    detail.insert(0, "festival_id", festival_id)
                    detail.insert(1, "target_date", target_date)
                    detail.insert(2, "mobility_profile", profile_name)
                    selected_details.append(detail)
                for hour in range(8, 24):
                    output_rows.append(
                        {
                            "festival_id": festival_id,
                            "date": target_date,
                            "hour": hour,
                            "count": round(block["hourly"][hour], 1),
                            "target_type": "festival",
                            "place_name": "",
                            "mobility_profile": profile_name,
                        }
                    )

    return pd.DataFrame(output_rows), pd.concat(selected_details, ignore_index=True)


def source_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": "bus",
                "provider": "Busan Metropolitan City",
                "source_page": BUS_SOURCE_PAGE,
                "source_file": BUS_SOURCE_PATH.name,
                "source_observation_date": "2023-07-31",
                "observation_basis": "2023-07-31 published route-stop half-hour profile",
                "mapping_method": "nearby stops aggregated and hourly profile transferred to festival dates",
                "applies_to_mobility_profiles": "haeundae|samnak|centum",
                "is_transferred_proxy": True,
                "is_festival_day_observation": False,
            },
            {
                "source": "road",
                "provider": "Busan Metropolitan City",
                "source_page": ROAD_SOURCE_PAGE,
                "source_file": ROAD_SOURCE_PATH.name,
                "source_observation_date": "2024 traffic survey profiles",
                "observation_basis": "2024 designated field traffic survey dates",
                "mapping_method": "nearby survey point directions aggregated and hourly profile transferred to festival dates",
                "applies_to_mobility_profiles": "haeundae|samnak|centum",
                "is_transferred_proxy": True,
                "is_festival_day_observation": False,
            },
            {
                "source": "footfall",
                "provider": "Busan Haeundae-gu / Culture Big Data Platform",
                "source_page": "https://www.data.go.kr/data/1219435/linkedData.do",
                "source_file": "",
                "source_observation_date": "",
                "observation_basis": "full CSV requires authenticated platform download; public sample is insufficient",
                "mapping_method": "not used",
                "applies_to_mobility_profiles": "",
                "is_transferred_proxy": False,
                "is_festival_day_observation": False,
            },
        ]
    )


def main() -> None:
    RAW_MOBILITY_DIR.mkdir(parents=True, exist_ok=True)
    download_if_missing(BUS_SOURCE_URL, BUS_SOURCE_PATH)
    download_if_missing(ROAD_SOURCE_URL, ROAD_SOURCE_PATH)
    bus, bus_selected = build_bus_baseline()
    road, road_selected = build_road_baseline()
    bus.to_csv(BUS_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    road.to_csv(ROAD_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    bus_selected.to_csv(BUS_SELECTED_PATH, index=False, encoding="utf-8-sig")
    road_selected.to_csv(ROAD_SELECTED_PATH, index=False, encoding="utf-8-sig")
    source_metadata().to_csv(METADATA_PATH, index=False, encoding="utf-8-sig")
    print(f"saved bus baseline: {BUS_OUTPUT_PATH} ({len(bus):,} rows)")
    print(f"saved road baseline: {ROAD_OUTPUT_PATH} ({len(road):,} rows)")
    print(f"saved source metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
