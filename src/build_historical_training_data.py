"""Build historical festival congestion training data from public files.

Sources:
    data.go.kr - Busan Transportation Corporation hourly boarding/alighting data
    https://www.data.go.kr/data/3057229/fileData.do
    BIFF official closing reports - annual festival admissions

Optional local mobility sources:
    data/raw/mobility/bus.csv
    data/raw/mobility/road.csv
    data/raw/mobility/footfall.csv

The public sources are mobility proxies, not direct festival gate counts. The
script combines every available channel and records which channels contributed
to each score. Missing channels are never replaced with invented values.

Food and cafe labels use Busan's official administrative-dong monthly/hourly
card-use and visiting-population averages. They are area-demand proxies, not
store occupancy observations. One row is created per festival/month/hour and
category; the same area value is never copied once per nearby venue.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote

import pandas as pd
import requests

try:
    from .config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CACHE_DIR,
        FOOD_CAFE_MODEL_CATEGORY,
        MAX_NEARBY_DISTANCE_M,
        PROCESSED_DIR,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
    )
except ImportError:
    from config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CACHE_DIR,
        FOOD_CAFE_MODEL_CATEGORY,
        MAX_NEARBY_DISTANCE_M,
        PROCESSED_DIR,
        PUBLIC_DATA_SERVICE_KEY,
        RAW_DIR,
        SUPPORTED_FESTIVALS,
    )


SOURCE_PAGE_URL = "https://www.data.go.kr/data/3057229/fileData.do"
DOWNLOAD_URL_TEMPLATE = (
    "https://www.data.go.kr/cmm/cmm/fileDownload.do"
    "?atchFileId={file_id}&fileDetailSn=1&insertDataPrcus=N"
)
WEATHER_SOURCE_PAGE_URL = "https://www.data.go.kr/data/15057210/openapi.do"
ASOS_HOURLY_URL = (
    "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
)
BUSAN_ASOS_STATION_ID = "159"

RAW_TRANSIT_DIR = RAW_DIR / "transit_ridership"
RAW_WEATHER_DIR = RAW_DIR / "weather_asos"
RAW_MOBILITY_DIR = RAW_DIR / "mobility"
RAW_VISITOR_COUNT_PATH = RAW_DIR / "visitor_counts" / "festival_attendance.csv"
AREA_ACTIVITY_CACHE_DIR = CACHE_DIR
OUTPUT_PATH = PROCESSED_DIR / "historical_training_data.csv"
METADATA_PATH = PROCESSED_DIR / "historical_training_metadata.csv"
WEATHER_OUTPUT_PATH = PROCESSED_DIR / "historical_weather_data.csv"

AREA_ACTIVITY_SOURCE_FILES = {
    "card_hourly": {
        "url": "https://data.busan.go.kr/bdip/opendata/DATA_202411250232503760",
        "source_page": "https://www.data.go.kr/data/15147852/fileData.do",
        "filename": "busan_card_hourly.xlsx",
    },
    "living_population_hourly": {
        "url": "https://data.busan.go.kr/bdip/opendata/DATA_202411250501368840",
        "source_page": "https://www.data.go.kr/data/15142761/fileData.do",
        "filename": "busan_living_population_hourly.xlsx",
    },
    "card_industry": {
        "url": "https://data.busan.go.kr/bdip/opendata/DATA_202411250233191510",
        "source_page": "https://www.data.go.kr/data/15147853/fileData.do",
        "filename": "busan_card_industry.xlsx",
    },
}

PUBLIC_TRANSIT_FILES = {
    2022: {
        "file_id": "FILE_000000002682086",
        "filename": "busan_metro_hourly_2022.csv",
    },
    2023: {
        "file_id": "FILE_000000002871302",
        "filename": "busan_metro_hourly_2023.csv",
    },
    2024: {
        "file_id": "FILE_000000003092308",
        "filename": "busan_metro_hourly_2024.csv",
    },
    2025: {
        "file_id": "FILE_000000003585709",
        "filename": "busan_metro_hourly_2025.csv",
    },
}

TRAINING_COLUMNS = [
    "festival_id",
    "festival_name",
    "date",
    "festival_day",
    "hour",
    "time_label",
    "day_of_week",
    "is_weekend",
    "is_lunch_time",
    "is_dinner_time",
    "is_night_time",
    "is_opening_time",
    "is_closing_time",
    "is_main_event_time",
    "temperature",
    "rain_mm",
    "is_rain",
    "expected_total_visitors",
    "source_visitor_count",
    "visitor_count_scope",
    "visitor_count_source",
    "nearby_place_count",
    "nearby_avg_distance_m",
    "distance_m",
    "target_type",
    "place_category",
    "place_name",
    "source_metro_count",
    "source_bus_count",
    "source_road_count",
    "source_footfall_count",
    "mobility_sources_used",
    "mobility_source_count",
    "label_type",
    "label_scope",
    "source_observation_period",
    "source_venue",
    "source_area_name",
    "source_area_card_count",
    "source_area_visit_population",
    "source_food_service_card_count",
    "label_source",
    "reference_source",
    "label_calibration",
    "congestion_score",
]

MOBILITY_SOURCE_FILES = {
    "bus": RAW_MOBILITY_DIR / "bus.csv",
    "road": RAW_MOBILITY_DIR / "road.csv",
    "footfall": RAW_MOBILITY_DIR / "footfall.csv",
}
MOBILITY_WEIGHTS = {
    "metro": 0.40,
    "bus": 0.25,
    "road": 0.15,
    "footfall": 0.20,
}
MOBILITY_SOURCE_PAGES = {
    "metro": SOURCE_PAGE_URL,
    "bus": "https://www.data.go.kr/data/15123610/fileData.do",
    "road": "https://www.busan.go.kr/depart/trafficcensus0101/1671093",
    "footfall": "https://www.data.go.kr/data/1219435/linkedData.do",
}
MOBILITY_REQUIRED_COLUMNS = {"festival_id", "date", "hour", "count"}
VISITOR_COUNT_REQUIRED_COLUMNS = {
    "festival_id",
    "year",
    "visitor_count",
    "count_scope",
    "source_page",
}

AREA_PROXY_WEIGHTS = {
    "area_card": 0.50,
    "area_visit_population": 0.50,
}
AREA_PROXY_CALIBRATION_YEARS = (2023, 2024)
AREA_PROXY_CALIBRATION_QUANTILES = (0.05, 0.95)
VENUE_ADMIN_DONGS = {
    "다대포해수욕장": "사하구 다대1동",
    "해운대해수욕장": "해운대구 우1동",
    "광안리해수욕장": "수영구 광안2동",
    "삼락생태공원": "사상구 삼락동",
    "영화의전당": "해운대구 우2동",
    "센텀시티권 상영관": "해운대구 우2동",
}


@dataclass(frozen=True)
class StationProxy:
    station_name: str
    place_name: str
    distance_m: int
    aliases: tuple[str, ...] = ()

    @property
    def match_names(self) -> tuple[str, ...]:
        return (self.station_name, *self.aliases)


@dataclass(frozen=True)
class FestivalConfig:
    festival_id: str
    festival_name: str
    expected_total_visitors: int
    main_event_hour: int
    temperature: float
    rain_mm: float
    stations: tuple[StationProxy, ...]


@dataclass(frozen=True)
class FestivalPeriod:
    start_date: str
    end_date: str
    date_basis: str
    venue: str
    event_source_page: str
    stations: tuple[StationProxy, ...] | None = None
    mobility_profile: str | None = None


HAEUNDAE_STATIONS = (
    StationProxy("해운대", "해운대역 주변", 420),
    StationProxy("중동", "중동역 주변", 650),
    StationProxy("동백", "동백역 주변", 780),
)
DADAEPO_STATIONS = (
    StationProxy("다대포해수욕장", "다대포해수욕장역 주변", 300),
)
GWANGALLI_STATIONS = (
    StationProxy("금련산", "금련산역 주변", 500),
    StationProxy("광안", "광안역 주변", 850),
)
SAMNAK_STATIONS = (
    StationProxy("사상", "사상역 주변", 600),
    StationProxy("덕포", "덕포역 주변", 900),
    StationProxy("모라", "모라역 주변", 1100),
)
CENTUM_STATIONS = (
    StationProxy("센텀시티", "센텀시티역 주변", 250),
    StationProxy("벡스코", "벡스코역 주변", 600),
    StationProxy("동백", "동백역 주변", 1000),
)


FESTIVALS = {
    "busan_sea_festival": FestivalConfig(
        festival_id="busan_sea_festival",
        festival_name=SUPPORTED_FESTIVALS["busan_sea_festival"],
        expected_total_visitors=80000,
        main_event_hour=19,
        temperature=29.0,
        rain_mm=0.0,
        stations=HAEUNDAE_STATIONS,
    ),
    "busan_rock_festival": FestivalConfig(
        festival_id="busan_rock_festival",
        festival_name=SUPPORTED_FESTIVALS["busan_rock_festival"],
        expected_total_visitors=65000,
        main_event_hour=20,
        temperature=22.0,
        rain_mm=0.0,
        stations=SAMNAK_STATIONS,
    ),
    "busan_film_festival": FestivalConfig(
        festival_id="busan_film_festival",
        festival_name=SUPPORTED_FESTIVALS["busan_film_festival"],
        expected_total_visitors=120000,
        main_event_hour=18,
        temperature=21.0,
        rain_mm=0.0,
        stations=CENTUM_STATIONS,
    ),
}

# Date basis:
# - Historical periods can be any length; they are not limited to three days.
# - Dates and venues are recorded from official festival pages/reports.
# - When an event used multiple beaches, stations aggregate the listed venues
#   for the full event period because program-by-venue hourly schedules are not
#   available in the ridership source.
FESTIVAL_PERIODS = {
    "busan_sea_festival": {
        2022: FestivalPeriod(
            start_date="2022-07-30",
            end_date="2022-08-07",
            date_basis="official_event_period",
            venue="다대포해수욕장|해운대해수욕장|광안리해수욕장",
            event_source_page="https://www.busan.go.kr/nbtnewsBU/1535768",
            stations=HAEUNDAE_STATIONS + DADAEPO_STATIONS + GWANGALLI_STATIONS,
            mobility_profile="haeundae",
        ),
        2023: FestivalPeriod(
            start_date="2023-08-01",
            end_date="2023-08-06",
            date_basis="official_event_period",
            venue="해운대해수욕장|다대포해수욕장",
            event_source_page="https://www.busan.go.kr/eng/bsevents/1570395",
            stations=HAEUNDAE_STATIONS + DADAEPO_STATIONS,
            mobility_profile="haeundae",
        ),
        2024: FestivalPeriod(
            start_date="2024-07-26",
            end_date="2024-07-28",
            date_basis="official_event_period",
            venue="다대포해수욕장",
            event_source_page="https://www.busan.go.kr/jumin04/1639776",
            stations=DADAEPO_STATIONS,
        ),
        2025: FestivalPeriod(
            start_date="2025-08-01",
            end_date="2025-08-03",
            date_basis="official_event_period",
            venue="다대포해수욕장",
            event_source_page="https://www.busan.go.kr/mayor/news/1690831",
            stations=DADAEPO_STATIONS,
        ),
    },
    "busan_rock_festival": {
        2022: FestivalPeriod(
            start_date="2022-10-01",
            end_date="2022-10-02",
            date_basis="official_event_period",
            venue="삼락생태공원",
            event_source_page="https://www.busan.go.kr/nbtnewsBU/1541241",
            mobility_profile="samnak",
        ),
        2023: FestivalPeriod(
            start_date="2023-10-07",
            end_date="2023-10-08",
            date_basis="official_event_period",
            venue="삼락생태공원",
            event_source_page="https://www.busan.go.kr/nbtnewsBU/1576258",
            mobility_profile="samnak",
        ),
        2024: FestivalPeriod(
            start_date="2024-10-04",
            end_date="2024-10-06",
            date_basis="official_event_period",
            venue="삼락생태공원",
            event_source_page="https://www.busan.go.kr/nbtnewsBU/1628694",
            mobility_profile="samnak",
        ),
        2025: FestivalPeriod(
            start_date="2025-09-26",
            end_date="2025-09-28",
            date_basis="official_event_period",
            venue="삼락생태공원",
            event_source_page="https://www.busan.go.kr/nbtnewsBU/1680226",
            mobility_profile="samnak",
        ),
    },
    "busan_film_festival": {
        2022: FestivalPeriod(
            start_date="2022-10-05",
            end_date="2022-10-14",
            date_basis="official_event_period",
            venue="영화의전당|센텀시티권 상영관",
            event_source_page="https://www.biff.kr/kor/img/cont/2022_report_kor.pdf",
            mobility_profile="centum",
        ),
        2023: FestivalPeriod(
            start_date="2023-10-04",
            end_date="2023-10-13",
            date_basis="official_event_period",
            venue="영화의전당|센텀시티권 상영관",
            event_source_page="https://www.biff.kr/kor/html/archive/arc_history.asp?page_name=summary&pyear=2023",
            mobility_profile="centum",
        ),
        2024: FestivalPeriod(
            start_date="2024-10-02",
            end_date="2024-10-11",
            date_basis="official_event_period",
            venue="영화의전당|센텀시티권 상영관",
            event_source_page="https://www.biff.kr/kor/html/archive/arc_history.asp?page_name=summary&pyear=2024",
            mobility_profile="centum",
        ),
        2025: FestivalPeriod(
            start_date="2025-09-17",
            end_date="2025-09-26",
            date_basis="official_event_period",
            venue="영화의전당|센텀시티권 상영관",
            event_source_page="https://www.biff.kr/kor/img/cont/2025_report_kor.pdf",
            mobility_profile="centum",
        ),
    },
}

HOURS = tuple(range(8, 24))
HOUR_COLUMN_BY_HOUR = {
    hour: (f"{hour:02d}시-{hour + 1:02d}시" if hour < 24 else "24시-01시")
    for hour in HOURS
}


def parse_iso_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def daterange(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def download_public_csvs() -> dict[int, Path]:
    RAW_TRANSIT_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}

    for year, info in PUBLIC_TRANSIT_FILES.items():
        path = RAW_TRANSIT_DIR / info["filename"]
        paths[year] = path
        if path.exists() and path.stat().st_size > 0:
            print(f"skip existing raw csv: {path}")
            continue

        url = DOWNLOAD_URL_TEMPLATE.format(file_id=info["file_id"])
        print(f"download {year}: {url}")
        response = requests.get(
            url,
            headers={"User-Agent": "festival-congestion-ai/1.0"},
            timeout=60,
        )
        response.raise_for_status()

        content = response.content
        if content[:100].lstrip().lower().startswith(b"<!doctype html"):
            raise RuntimeError(
                f"Expected CSV but received HTML for {year}. Check {SOURCE_PAGE_URL}"
            )

        path.write_bytes(content)
        print(f"saved raw csv: {path} ({path.stat().st_size:,} bytes)")

    return paths


def download_area_activity_files() -> dict[str, Path]:
    """Download Busan's official area-activity XLSX files into the cache."""
    AREA_ACTIVITY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for source_name, info in AREA_ACTIVITY_SOURCE_FILES.items():
        path = AREA_ACTIVITY_CACHE_DIR / info["filename"]
        paths[source_name] = path
        if path.exists() and path.stat().st_size > 0:
            print(f"skip existing area activity file: {path}")
            continue

        print(f"download area activity source: {info['source_page']}")
        response = requests.get(
            info["url"],
            headers={"User-Agent": "festival-congestion-ai/1.0"},
            timeout=180,
        )
        response.raise_for_status()
        content = response.content
        if not content.startswith(b"PK"):
            raise RuntimeError(
                f"Expected XLSX but received another format from "
                f"{info['source_page']}"
            )
        path.write_bytes(content)
        print(f"saved area activity file: {path} ({path.stat().st_size:,} bytes)")

    return paths


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_area_source_columns(
    df: pd.DataFrame,
    required: set[str],
    source_name: str,
) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{source_name} is missing columns: {missing}")


def normalize_hourly_area_source(
    df: pd.DataFrame,
    *,
    count_column: str,
    source_name: str,
) -> pd.DataFrame:
    """Normalize one administrative-dong/month/hour observation source."""
    required = {"기준년월", "행정동명", "시간대", count_column}
    _validate_area_source_columns(df, required, source_name)

    result = df[list(required)].copy()
    result["source_observation_period"] = pd.to_numeric(
        result["기준년월"],
        errors="coerce",
    )
    result["source_area_name"] = (
        result["행정동명"].fillna("").astype(str).str.strip()
    )
    # The official file contains a small number of administrative codes whose
    # dong name is blank. They cannot be mapped spatially, so exclude them
    # instead of inventing a name.
    result = result[result["source_area_name"] != ""].copy()
    result["hour"] = pd.to_numeric(
        result["시간대"].astype(str).str.extract(r"^(\d{1,2})시$")[0],
        errors="coerce",
    )
    result["count"] = pd.to_numeric(result[count_column], errors="coerce")

    period = result["source_observation_period"]
    period_month = period.mod(100)
    invalid = (
        period.isna()
        | ~period.between(200001, 210012)
        | ~period_month.between(1, 12)
        | result["hour"].isna()
        | ~result["hour"].between(0, 23)
        | result["count"].isna()
        | (result["count"] < 0)
    )
    if invalid.any():
        bad_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(f"{source_name} has invalid rows: {bad_rows}")

    result["source_observation_period"] = period.astype(int)
    result["hour"] = result["hour"].astype(int)
    return (
        result.groupby(
            ["source_observation_period", "source_area_name", "hour"],
            as_index=False,
        )["count"]
        .sum()
        .sort_values(
            ["source_observation_period", "source_area_name", "hour"]
        )
        .reset_index(drop=True)
    )


def normalize_industry_area_source(
    df: pd.DataFrame,
    *,
    source_name: str,
) -> pd.DataFrame:
    """Normalize administrative-dong/month/industry card-use observations."""
    required = {
        "기준년월",
        "행정동명",
        "업종대분류",
        "평균이용건수",
    }
    _validate_area_source_columns(df, required, source_name)

    result = df[list(required)].copy()
    result["source_observation_period"] = pd.to_numeric(
        result["기준년월"],
        errors="coerce",
    )
    result["source_area_name"] = (
        result["행정동명"].fillna("").astype(str).str.strip()
    )
    result["industry"] = (
        result["업종대분류"].fillna("").astype(str).str.strip()
    )
    result = result[result["source_area_name"] != ""].copy()
    result["count"] = pd.to_numeric(
        result["평균이용건수"],
        errors="coerce",
    )
    period = result["source_observation_period"]
    period_month = period.mod(100)
    invalid = (
        period.isna()
        | ~period.between(200001, 210012)
        | ~period_month.between(1, 12)
        | (result["industry"] == "")
        | result["count"].isna()
        | (result["count"] < 0)
    )
    if invalid.any():
        bad_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(f"{source_name} has invalid rows: {bad_rows}")

    result["source_observation_period"] = period.astype(int)
    return (
        result.groupby(
            ["source_observation_period", "source_area_name", "industry"],
            as_index=False,
        )["count"]
        .sum()
        .sort_values(
            ["source_observation_period", "source_area_name", "industry"]
        )
        .reset_index(drop=True)
    )


def load_area_activity_sources(
    paths: dict[str, Path],
) -> dict[str, pd.DataFrame]:
    """Load and validate the three official Busan area-proxy files."""
    return {
        "card_hourly": normalize_hourly_area_source(
            pd.read_excel(paths["card_hourly"]),
            count_column="평균이용건수",
            source_name="card_hourly",
        ),
        "living_population_hourly": normalize_hourly_area_source(
            pd.read_excel(paths["living_population_hourly"]),
            count_column="평균방문인구수",
            source_name="living_population_hourly",
        ),
        "card_industry": normalize_industry_area_source(
            pd.read_excel(paths["card_industry"]),
            source_name="card_industry",
        ),
    }


def event_months(start: date, end: date) -> list[int]:
    """Return each YYYYMM touched by an event period."""
    months: list[int] = []
    current = date(start.year, start.month, 1)
    final = date(end.year, end.month, 1)
    while current <= final:
        months.append(current.year * 100 + current.month)
        current = (
            date(current.year + 1, 1, 1)
            if current.month == 12
            else date(current.year, current.month + 1, 1)
        )
    return months


def admin_dongs_for_period(period: FestivalPeriod) -> tuple[str, ...]:
    """Map each official venue name to its administrative dong."""
    venue_names = [name.strip() for name in period.venue.split("|") if name.strip()]
    missing = [name for name in venue_names if name not in VENUE_ADMIN_DONGS]
    if missing:
        raise ValueError(
            "Missing administrative-dong mapping for venue(s): "
            + ", ".join(missing)
        )
    return tuple(dict.fromkeys(VENUE_ADMIN_DONGS[name] for name in venue_names))


def _area_hourly_for_period(
    *,
    card_hourly: pd.DataFrame,
    living_hourly: pd.DataFrame,
    area_names: tuple[str, ...],
    observation_period: int,
    festival_id: str,
) -> tuple[pd.DataFrame, int]:
    card = card_hourly[
        (card_hourly["source_observation_period"] == observation_period)
        & card_hourly["source_area_name"].isin(area_names)
        & card_hourly["hour"].isin(HOURS)
    ]
    living = living_hourly[
        (living_hourly["source_observation_period"] == observation_period)
        & living_hourly["source_area_name"].isin(area_names)
        & living_hourly["hour"].isin(HOURS)
    ]
    expected_source_rows = len(area_names) * len(HOURS)
    if len(card) != expected_source_rows or len(living) != expected_source_rows:
        raise ValueError(
            "Incomplete area activity observations for "
            f"{festival_id} {observation_period}: "
            f"card={len(card)}, living={len(living)}, "
            f"expected={expected_source_rows}"
        )

    # A multi-venue festival should not look busier merely because more
    # administrative dongs were listed. Use the mean activity per dong.
    area_hourly = (
        card.groupby("hour", as_index=False)["count"]
        .mean()
        .rename(columns={"count": "source_area_card_count"})
        .merge(
            living.groupby("hour", as_index=False)["count"]
            .mean()
            .rename(
                columns={
                    "count": "source_area_visit_population",
                }
            ),
            on="hour",
            how="inner",
            validate="one_to_one",
        )
    )
    return area_hourly, len(card) + len(living)


def _area_proxy_calibration(
    observations: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    calibration_rows = observations[
        observations["source_year"].isin(AREA_PROXY_CALIBRATION_YEARS)
    ]
    if calibration_rows.empty:
        raise ValueError(
            "Area proxy calibration requires observations from "
            f"{AREA_PROXY_CALIBRATION_YEARS}."
        )

    low_quantile, high_quantile = AREA_PROXY_CALIBRATION_QUANTILES
    calibration: dict[str, tuple[float, float]] = {}
    for column in (
        "source_area_card_count",
        "source_area_visit_population",
    ):
        values = pd.to_numeric(calibration_rows[column], errors="coerce").dropna()
        low = float(values.quantile(low_quantile))
        high = float(values.quantile(high_quantile))
        if high <= low:
            raise ValueError(
                f"Area proxy calibration range is invalid for {column}."
            )
        calibration[column] = (low, high)
    return calibration


def _normalized_area_proxy_score(
    area_hourly: pd.DataFrame,
    calibration: dict[str, tuple[float, float]],
) -> pd.Series:
    weighted_sum = pd.Series(0.0, index=area_hourly.index)
    available_weight = pd.Series(0.0, index=area_hourly.index)

    for source_column, weight in (
        ("source_area_card_count", AREA_PROXY_WEIGHTS["area_card"]),
        (
            "source_area_visit_population",
            AREA_PROXY_WEIGHTS["area_visit_population"],
        ),
    ):
        values = pd.to_numeric(area_hourly[source_column], errors="coerce")
        low, high = calibration[source_column]
        normalized = ((values - low) / (high - low)).clip(0, 1)
        available = normalized.notna()
        weighted_sum += normalized.fillna(0) * weight
        available_weight += available.astype(float) * weight

    normalized_score = weighted_sum / available_weight.where(available_weight > 0)
    return (20 + normalized_score * 80).where(
        normalized_score.notna(),
        pd.NA,
    ).clip(0, 100).round(1)


def _area_proxy_calibration_label(
    calibration: dict[str, tuple[float, float]],
) -> str:
    card_low, card_high = calibration["source_area_card_count"]
    visit_low, visit_high = calibration["source_area_visit_population"]
    calibration_years = "|".join(
        str(year) for year in AREA_PROXY_CALIBRATION_YEARS
    )
    return (
        f"years={calibration_years};"
        f"quantiles={AREA_PROXY_CALIBRATION_QUANTILES[0]:.2f}|"
        f"{AREA_PROXY_CALIBRATION_QUANTILES[1]:.2f};"
        f"card={card_low:.3f}|{card_high:.3f};"
        f"visit={visit_low:.3f}|{visit_high:.3f}"
    )


def build_area_proxy_training_rows(
    sources: dict[str, pd.DataFrame],
    *,
    source_hashes: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one shared food/cafe area-demand row per month and hour.

    The source is a monthly daily average, not a festival-day or store-level
    observation. A single shared category prevents the same area label from
    being counted twice as independent food and cafe evidence.
    """
    card_hourly = sources["card_hourly"]
    living_hourly = sources["living_population_hourly"]
    card_industry = sources["card_industry"]
    available_periods = set(card_hourly["source_observation_period"])
    available_periods &= set(living_hourly["source_observation_period"])
    period_payloads: list[dict[str, object]] = []

    for festival_id, config in FESTIVALS.items():
        for year, period in FESTIVAL_PERIODS[festival_id].items():
            start = parse_iso_date(period.start_date)
            end = parse_iso_date(period.end_date)
            area_names = admin_dongs_for_period(period)

            for observation_period in event_months(start, end):
                if observation_period not in available_periods:
                    print(
                        "area activity source unavailable: "
                        f"{festival_id} {observation_period}"
                    )
                    continue

                area_hourly, matched_raw_rows = _area_hourly_for_period(
                    card_hourly=card_hourly,
                    living_hourly=living_hourly,
                    area_names=area_names,
                    observation_period=observation_period,
                    festival_id=festival_id,
                )
                area_hourly["festival_id"] = festival_id
                area_hourly["source_year"] = year
                area_hourly["source_observation_period"] = observation_period

                food_service = card_industry[
                    (
                        card_industry["source_observation_period"]
                        == observation_period
                    )
                    & card_industry["source_area_name"].isin(area_names)
                    & (card_industry["industry"] == "음식/주점")
                ]
                food_service_count: float | object = (
                    float(food_service["count"].mean())
                    if not food_service.empty
                    else pd.NA
                )
                month_start = date(
                    observation_period // 100,
                    observation_period % 100,
                    1,
                )
                anchor_date = max(start, month_start)
                period_payloads.append(
                    {
                        "festival_id": festival_id,
                        "config": config,
                        "period": period,
                        "year": year,
                        "start": start,
                        "end": end,
                        "anchor_date": anchor_date,
                        "area_names": area_names,
                        "observation_period": observation_period,
                        "area_hourly": area_hourly,
                        "matched_raw_rows": matched_raw_rows,
                        "food_service_count": food_service_count,
                    }
                )

    if not period_payloads:
        return pd.DataFrame(), pd.DataFrame()

    all_observations = pd.concat(
        [payload["area_hourly"] for payload in period_payloads],
        ignore_index=True,
    )
    calibration = _area_proxy_calibration(all_observations)
    calibration_label = _area_proxy_calibration_label(calibration)
    source_pages = "|".join(
        AREA_ACTIVITY_SOURCE_FILES[name]["source_page"]
        for name in (
            "card_hourly",
            "living_population_hourly",
        )
    )
    reference_source = AREA_ACTIVITY_SOURCE_FILES["card_industry"][
        "source_page"
    ]
    source_files = "|".join(
        AREA_ACTIVITY_SOURCE_FILES[name]["filename"]
        for name in (
            "card_hourly",
            "living_population_hourly",
            "card_industry",
        )
    )
    source_hashes = source_hashes or {}
    source_hash_label = "|".join(
        f"{name}={source_hashes[name]}"
        for name in sorted(source_hashes)
    )
    source_coverage = "|".join(
        (
            f"{name}="
            f"{int(frame['source_observation_period'].min())}-"
            f"{int(frame['source_observation_period'].max())}"
        )
        for name, frame in sorted(sources.items())
    )
    rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []

    for payload in period_payloads:
        config = payload["config"]
        area_hourly = payload["area_hourly"].copy()
        area_hourly["congestion_score"] = _normalized_area_proxy_score(
            area_hourly,
            calibration,
        )
        if area_hourly["congestion_score"].isna().any():
            raise ValueError(
                "Area activity observations have no usable counts for "
                f"{payload['festival_id']} {payload['observation_period']}"
            )

        start = payload["start"]
        anchor_date = payload["anchor_date"]
        source_area_name = "|".join(payload["area_names"])
        for area_row in area_hourly.to_dict("records"):
            row = base_row(
                config,
                anchor_date,
                festival_day=1,
                hour=int(area_row["hour"]),
                nearby_count=0,
                nearby_avg_distance=0,
            )
            row.update(
                {
                    "nearby_place_count": pd.NA,
                    "nearby_avg_distance_m": pd.NA,
                    "distance_m": pd.NA,
                    "target_type": "nearby",
                    "place_category": FOOD_CAFE_MODEL_CATEGORY,
                    "place_name": f"{source_area_name} 음식·카페 지역수요",
                    "source_ridership_count": pd.NA,
                    "source_year": payload["year"],
                    "source_stations": "",
                    "source_bus_count": pd.NA,
                    "source_road_count": pd.NA,
                    "source_footfall_count": pd.NA,
                    "mobility_sources_used": (
                        "area_card|area_visit_population"
                    ),
                    "mobility_source_count": 2,
                    "label_type": "area_activity_proxy",
                    "label_scope": (
                        "administrative_dong_monthly_hourly_baseline"
                    ),
                    "source_observation_period": str(
                        payload["observation_period"]
                    ),
                    "source_venue": payload["period"].venue,
                    "source_area_name": source_area_name,
                    "source_area_card_count": area_row[
                        "source_area_card_count"
                    ],
                    "source_area_visit_population": area_row[
                        "source_area_visit_population"
                    ],
                    "source_food_service_card_count": payload[
                        "food_service_count"
                    ],
                    "label_source": source_pages,
                    "reference_source": reference_source,
                    "label_calibration": calibration_label,
                    "congestion_score": area_row["congestion_score"],
                }
            )
            rows.append(row)

        period = payload["period"]
        metadata_rows.append(
            {
                "festival_id": payload["festival_id"],
                "festival_name": config.festival_name,
                "year": payload["year"],
                "start_date": start.isoformat(),
                "end_date": payload["end"].isoformat(),
                "date_basis": "monthly_daily_average_event_month_anchor",
                "venue": period.venue,
                "data_kind": "area_activity_proxy",
                "source_observation_period": str(
                    payload["observation_period"]
                ),
                "source_area_name": source_area_name,
                "source_page": source_pages,
                "reference_source": reference_source,
                "source_file": source_files,
                "matched_raw_rows": payload["matched_raw_rows"],
                "food_service_card_count": payload[
                    "food_service_count"
                ],
                "generated_training_rows": len(area_hourly),
                "label_calibration": calibration_label,
                "source_sha256": source_hash_label,
                "source_coverage": source_coverage,
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(metadata_rows)


def has_public_data_key() -> bool:
    key = PUBLIC_DATA_SERVICE_KEY.strip()
    if not key:
        return False

    placeholder_markers = (
        "여기에",
        "입력",
        "너의",
        "YOUR_",
        "your_",
        "SERVICE_KEY",
        "service_key",
        "API_KEY",
        "api_key",
        "공공데이터포털",
        "서비스키",
    )
    return not any(marker in key for marker in placeholder_markers)


def normalized_public_data_key() -> str:
    return unquote(PUBLIC_DATA_SERVICE_KEY.strip())


def weather_cache_path(start: date, end: date) -> Path:
    return RAW_WEATHER_DIR / f"busan_asos_{start:%Y%m%d}_{end:%Y%m%d}.json"


def load_cached_weather_items(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items", payload)
    return items if isinstance(items, list) else [items]


def extract_weather_items(payload: dict) -> list[dict]:
    response = payload.get("response", {})
    header = response.get("header", {})
    result_code = str(header.get("resultCode", "")).strip()
    result_msg = str(header.get("resultMsg", "")).strip()

    if result_code and result_code not in {"00", "0"}:
        raise RuntimeError(f"ASOS API error {result_code}: {result_msg}")

    items = response.get("body", {}).get("items", {}).get("item", [])
    if isinstance(items, dict):
        return [items]
    if isinstance(items, list):
        return items
    return []


def request_weather_items(start: date, end: date) -> list[dict]:
    params = {
        "serviceKey": normalized_public_data_key(),
        "pageNo": 1,
        "numOfRows": 999,
        "dataType": "JSON",
        "dataCd": "ASOS",
        "dateCd": "HR",
        "startDt": f"{start:%Y%m%d}",
        "startHh": f"{min(HOURS):02d}",
        "endDt": f"{end:%Y%m%d}",
        "endHh": f"{max(HOURS):02d}",
        "stnIds": BUSAN_ASOS_STATION_ID,
    }
    response = requests.get(ASOS_HOURLY_URL, params=params, timeout=30)
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            "ASOS API did not return JSON. Check the public data service key."
        ) from exc

    return extract_weather_items(payload)


def unique_weather_periods() -> list[tuple[date, date]]:
    periods = {
        (parse_iso_date(period.start_date), parse_iso_date(period.end_date))
        for periods_by_year in FESTIVAL_PERIODS.values()
        for period in periods_by_year.values()
    }
    return sorted(periods)


def to_float(value: object, default: float | None = None) -> float | None:
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def normalize_weather_items(items: list[dict]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for item in items:
        tm = pd.to_datetime(item.get("tm"), errors="coerce")
        if pd.isna(tm):
            continue

        rows.append(
            {
                "date": tm.date().isoformat(),
                "hour": int(tm.hour),
                "temperature": to_float(item.get("ta")),
                "rain_mm": to_float(item.get("rn"), 0.0),
                "humidity_pct": to_float(item.get("hm")),
                "wind_speed_mps": to_float(item.get("ws")),
                "station_id": item.get("stnId", BUSAN_ASOS_STATION_ID),
                "station_name": item.get("stnNm", "Busan"),
                "source": WEATHER_SOURCE_PAGE_URL,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "date",
                "hour",
                "temperature",
                "rain_mm",
                "humidity_pct",
                "wind_speed_mps",
                "station_id",
                "station_name",
                "source",
            ]
        )

    result = pd.DataFrame(rows)
    return result.drop_duplicates(["date", "hour"], keep="last")


def download_weather_data() -> pd.DataFrame:
    RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    all_items: list[dict] = []
    missing_cache_count = 0

    for start, end in unique_weather_periods():
        cache_path = weather_cache_path(start, end)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            print(f"skip existing weather json: {cache_path}")
            all_items.extend(load_cached_weather_items(cache_path))
            continue

        if not has_public_data_key():
            missing_cache_count += 1
            continue

        print(f"download weather: {start} ~ {end}")
        try:
            items = request_weather_items(start, end)
        except requests.RequestException as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {status_code}" if status_code else type(exc).__name__
            print(
                f"warning: weather download failed for {start} ~ {end} "
                f"({detail}); continuing without observed weather"
            )
            continue
        cache_path.write_text(
            json.dumps(
                {
                    "source": WEATHER_SOURCE_PAGE_URL,
                    "station_id": BUSAN_ASOS_STATION_ID,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "items": items,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        all_items.extend(items)

    if missing_cache_count:
        print(
            "warning: weather data was not downloaded because "
            "PUBLIC_DATA_SERVICE_KEY/WEATHER_SERVICE_KEY is not set."
        )

    return normalize_weather_items(all_items)


def apply_weather(training_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    if weather_df.empty:
        return training_df

    weather_features = weather_df[["date", "hour", "temperature", "rain_mm"]].rename(
        columns={
            "temperature": "observed_temperature",
            "rain_mm": "observed_rain_mm",
        }
    )
    result = training_df.merge(weather_features, on=["date", "hour"], how="left")

    result["temperature"] = result["observed_temperature"].fillna(result["temperature"])
    result["rain_mm"] = result["observed_rain_mm"].fillna(result["rain_mm"])
    result["is_rain"] = (pd.to_numeric(result["rain_mm"], errors="coerce").fillna(0) > 0).astype(int)

    return result.drop(columns=["observed_temperature", "observed_rain_mm"])


def read_public_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            df = pd.read_csv(path, encoding=encoding, low_memory=False)
            df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not read {path} with utf-8-sig/cp949/euc-kr: {last_error}",
    )


def load_observed_visitor_counts() -> pd.DataFrame:
    """Load traceable annual attendance totals without inventing missing years."""
    if not RAW_VISITOR_COUNT_PATH.exists():
        print(f"optional visitor count source not found: {RAW_VISITOR_COUNT_PATH}")
        return pd.DataFrame(columns=sorted(VISITOR_COUNT_REQUIRED_COLUMNS))

    result = read_public_csv(RAW_VISITOR_COUNT_PATH).copy()
    missing = sorted(VISITOR_COUNT_REQUIRED_COLUMNS.difference(result.columns))
    if missing:
        raise ValueError(f"{RAW_VISITOR_COUNT_PATH} is missing columns: {missing}")

    result["festival_id"] = result["festival_id"].astype(str).str.strip()
    result["year"] = pd.to_numeric(result["year"], errors="coerce")
    result["visitor_count"] = pd.to_numeric(
        result["visitor_count"], errors="coerce"
    )
    result["count_scope"] = result["count_scope"].astype(str).str.strip()
    result["source_page"] = result["source_page"].astype(str).str.strip()

    invalid = (
        ~result["festival_id"].isin(FESTIVALS)
        | result["year"].isna()
        | result["visitor_count"].isna()
        | (result["visitor_count"] <= 0)
        | (result["count_scope"] == "")
        | (result["source_page"] == "")
    )
    if invalid.any():
        bad_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(f"{RAW_VISITOR_COUNT_PATH} has invalid rows: {bad_rows}")

    result["year"] = result["year"].astype(int)
    result["visitor_count"] = result["visitor_count"].astype(int)
    if result.duplicated(["festival_id", "year"]).any():
        raise ValueError(
            f"{RAW_VISITOR_COUNT_PATH} has duplicate festival_id/year rows"
        )

    print(
        f"loaded observed visitor counts: {RAW_VISITOR_COUNT_PATH} "
        f"({len(result):,} rows)"
    )
    return result


def apply_observed_visitor_counts(
    training_df: pd.DataFrame,
    visitor_counts: pd.DataFrame,
) -> pd.DataFrame:
    result = training_df.copy()
    if visitor_counts.empty:
        result["source_visitor_count"] = pd.NA
        result["visitor_count_scope"] = ""
        result["visitor_count_source"] = ""
        return result

    source = visitor_counts.rename(
        columns={
            "year": "source_year",
            "visitor_count": "source_visitor_count",
            "count_scope": "visitor_count_scope",
            "source_page": "visitor_count_source",
        }
    )[
        [
            "festival_id",
            "source_year",
            "source_visitor_count",
            "visitor_count_scope",
            "visitor_count_source",
        ]
    ]
    result = result.merge(
        source,
        on=["festival_id", "source_year"],
        how="left",
        validate="many_to_one",
    )
    result["source_visitor_count"] = result["source_visitor_count"].astype("Int64")
    observed = result["source_visitor_count"].notna()
    result.loc[observed, "expected_total_visitors"] = result.loc[
        observed, "source_visitor_count"
    ]
    result["expected_total_visitors"] = result["expected_total_visitors"].astype(int)
    result["visitor_count_scope"] = result["visitor_count_scope"].fillna("")
    result["visitor_count_source"] = result["visitor_count_source"].fillna("")
    return result


def add_visitor_count_metadata(
    metadata_df: pd.DataFrame,
    visitor_counts: pd.DataFrame,
) -> pd.DataFrame:
    if visitor_counts.empty:
        result = metadata_df.copy()
        result["source_visitor_count"] = pd.NA
        result["visitor_count_scope"] = ""
        result["visitor_count_source"] = ""
        return result

    source = visitor_counts.rename(
        columns={
            "visitor_count": "source_visitor_count",
            "count_scope": "visitor_count_scope",
            "source_page": "visitor_count_source",
        }
    )[
        [
            "festival_id",
            "year",
            "source_visitor_count",
            "visitor_count_scope",
            "visitor_count_source",
        ]
    ]
    result = metadata_df.merge(
        source,
        on=["festival_id", "year"],
        how="left",
        validate="many_to_one",
    )
    result["source_visitor_count"] = result["source_visitor_count"].astype("Int64")
    return result


def load_optional_mobility_sources() -> dict[str, pd.DataFrame]:
    """Load validated, standardized mobility CSVs without fabricating gaps.

    Required columns are festival_id,date,hour,count. target_type and
    place_name are optional; omitted target_type defaults to festival. A nearby
    record must include place_name so it cannot be attached to the wrong place.
    """
    sources: dict[str, pd.DataFrame] = {}
    for source_name, path in MOBILITY_SOURCE_FILES.items():
        if not path.exists():
            print(f"optional mobility source not found: {path}")
            continue

        df = read_public_csv(path)
        missing = sorted(MOBILITY_REQUIRED_COLUMNS.difference(df.columns))
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")

        result = df.copy()
        result["festival_id"] = result["festival_id"].astype(str).str.strip()
        result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        result["hour"] = pd.to_numeric(result["hour"], errors="coerce")
        result["count"] = pd.to_numeric(result["count"], errors="coerce")
        if "target_type" not in result.columns:
            result["target_type"] = "festival"
        result["target_type"] = result["target_type"].fillna("festival").astype(str).str.strip()
        if "place_name" not in result.columns:
            result["place_name"] = ""
        result["place_name"] = result["place_name"].fillna("").astype(str).str.strip()

        invalid = (
            result["date"].isna()
            | result["hour"].isna()
            | ~result["hour"].between(0, 23)
            | result["count"].isna()
            | (result["count"] < 0)
            | ~result["target_type"].isin(["festival", "nearby"])
            | ((result["target_type"] == "nearby") & (result["place_name"] == ""))
        )
        if invalid.any():
            bad_rows = (result.index[invalid] + 2).tolist()[:10]
            raise ValueError(f"{path} has invalid mobility rows: {bad_rows}")

        keys = ["festival_id", "date", "hour", "target_type", "place_name"]
        sources[source_name] = result.groupby(keys, as_index=False)["count"].sum()
        print(f"loaded {source_name} mobility: {path} ({len(sources[source_name]):,} rows)")
    return sources


def apply_mobility_sources(
    training_df: pd.DataFrame,
    mobility_sources: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    result = training_df.rename(columns={"source_ridership_count": "source_metro_count"}).copy()
    keys = ["festival_id", "date", "hour", "target_type", "place_name"]
    result["place_name"] = result["place_name"].fillna("").astype(str)

    for source_name in ("bus", "road", "footfall"):
        output_col = f"source_{source_name}_count"
        source = mobility_sources.get(source_name)
        if source is None:
            result[output_col] = pd.NA
            continue
        result = result.merge(
            source.rename(columns={"count": output_col}),
            on=keys,
            how="left",
            validate="many_to_one",
        )
    return result


def normalize_ridership(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    required = {"역명", "년월일", "구분", *HOUR_COLUMN_BY_HOUR.values()}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    keep_columns = ["역명", "년월일", "구분", *HOUR_COLUMN_BY_HOUR.values()]
    result = df[keep_columns].copy()
    result["역명"] = result["역명"].astype(str).str.strip()
    result["년월일"] = pd.to_datetime(result["년월일"], errors="coerce").dt.date

    for col in HOUR_COLUMN_BY_HOUR.values():
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)

    result = result.dropna(subset=["년월일"])
    return result


def build_station_alias_map(stations: tuple[StationProxy, ...]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for station in stations:
        for name in station.match_names:
            alias_map[name] = station.station_name
    return alias_map


def station_rows_for_period(
    ridership: pd.DataFrame,
    stations: tuple[StationProxy, ...],
    start: date,
    end: date,
) -> pd.DataFrame:
    alias_map = build_station_alias_map(stations)
    selected = ridership[
        ridership["년월일"].between(start, end)
        & ridership["역명"].isin(alias_map.keys())
    ].copy()
    selected["canonical_station"] = selected["역명"].map(alias_map)
    return selected


def count_for_station_date_hour(
    station_rows: pd.DataFrame,
    station_name: str,
    current_date: date,
    hour: int,
) -> float:
    hour_column = HOUR_COLUMN_BY_HOUR[hour]
    matched = station_rows[
        (station_rows["canonical_station"] == station_name)
        & (station_rows["년월일"] == current_date)
    ]
    if matched.empty:
        return 0.0
    return float(matched[hour_column].sum())


def time_features(current_date: date, hour: int, main_event_hour: int) -> dict[str, int | str]:
    next_hour = 1 if hour == 24 else hour + 1
    return {
        "hour": hour,
        "time_label": f"{hour:02d}:00~{next_hour:02d}:00",
        "day_of_week": current_date.weekday(),
        "is_weekend": int(current_date.weekday() >= 5),
        "is_lunch_time": int(11 <= hour <= 13),
        "is_dinner_time": int(17 <= hour <= 20),
        "is_night_time": int(20 <= hour <= 23),
        "is_opening_time": int(8 <= hour <= 10),
        "is_closing_time": int(22 <= hour <= 24),
        "is_main_event_time": int(hour == main_event_hour),
    }


def base_row(
    config: FestivalConfig,
    current_date: date,
    festival_day: int,
    hour: int,
    nearby_count: int,
    nearby_avg_distance: float,
) -> dict[str, object]:
    row: dict[str, object] = {
        "festival_id": config.festival_id,
        "festival_name": config.festival_name,
        "date": current_date.isoformat(),
        "festival_day": festival_day,
        "temperature": config.temperature,
        "rain_mm": config.rain_mm,
        "is_rain": int(config.rain_mm > 0),
        "expected_total_visitors": config.expected_total_visitors,
        "nearby_place_count": nearby_count,
        "nearby_avg_distance_m": round(nearby_avg_distance, 1),
    }
    row.update(time_features(current_date, hour, config.main_event_hour))
    return row


def scale_scores(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    normalized_columns: dict[str, str] = {}
    group_columns = ["festival_id", "target_type"]
    if "source_year" in result.columns:
        group_columns.append("source_year")
    for source_name in MOBILITY_WEIGHTS:
        count_col = f"source_{source_name}_count"
        normalized_col = f"_{source_name}_normalized"
        result[count_col] = pd.to_numeric(result[count_col], errors="coerce")
        group_max = result.groupby(group_columns)[count_col].transform("max")
        result[normalized_col] = (result[count_col] / group_max.where(group_max > 0)).clip(0, 1)
        normalized_columns[source_name] = normalized_col

    weighted_sum = pd.Series(0.0, index=result.index)
    available_weight = pd.Series(0.0, index=result.index)
    sources_used: list[pd.Series] = []
    for source_name, weight in MOBILITY_WEIGHTS.items():
        values = result[normalized_columns[source_name]]
        available = values.notna()
        weighted_sum += values.fillna(0) * weight
        available_weight += available.astype(float) * weight
        sources_used.append(pd.Series(source_name, index=result.index).where(available, ""))

    normalized_score = weighted_sum / available_weight.where(available_weight > 0)
    result["congestion_score"] = (20 + normalized_score * 80).where(
        normalized_score.notna(), 0
    ).clip(0, 100).round(1)
    source_frame = pd.concat(sources_used, axis=1)
    result["mobility_sources_used"] = source_frame.apply(
        lambda row: "|".join(value for value in row if value), axis=1
    )
    result["mobility_source_count"] = source_frame.ne("").sum(axis=1)
    result = result.drop(columns=list(normalized_columns.values()))
    return result


def add_mobility_label_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Describe generated transit/mobility scores without calling them observed."""
    result = df.copy()
    result["label_type"] = "mobility_proxy"
    result["label_scope"] = result["target_type"].map(
        {
            "festival": "festival_area_hourly_mobility_proxy",
            "nearby": "station_hourly_ridership_proxy",
        }
    ).fillna("hourly_mobility_proxy")
    result["source_observation_period"] = result["date"].astype(str)
    result["source_area_name"] = ""
    result["source_area_card_count"] = pd.NA
    result["source_area_visit_population"] = pd.NA
    result["source_food_service_card_count"] = pd.NA
    result["label_source"] = result["mobility_sources_used"].map(
        lambda value: "|".join(
            MOBILITY_SOURCE_PAGES[source]
            for source in str(value).split("|")
            if source in MOBILITY_SOURCE_PAGES
        )
    )
    result["reference_source"] = ""
    result["label_calibration"] = ""
    return result


def clear_unobserved_area_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep monthly area labels independent of invented day/weather values."""
    result = df.copy()
    proxy_rows = result["label_type"].eq("area_activity_proxy")
    for column in AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES:
        result.loc[proxy_rows, column] = pd.NA
    return result


def build_training_rows(ridership_by_year: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []

    for festival_id, config in FESTIVALS.items():
        for year, period in FESTIVAL_PERIODS[festival_id].items():
            stations = tuple(
                station
                for station in (period.stations or config.stations)
                if station.distance_m <= MAX_NEARBY_DISTANCE_M
            )
            nearby_count = len(stations)
            nearby_avg_distance = sum(s.distance_m for s in stations) / nearby_count
            start = parse_iso_date(period.start_date)
            end = parse_iso_date(period.end_date)
            ridership = ridership_by_year[year]
            station_rows = station_rows_for_period(ridership, stations, start, end)
            present_stations = sorted(station_rows["canonical_station"].dropna().unique())
            missing_stations = [
                station.station_name
                for station in stations
                if station.station_name not in present_stations
            ]

            if missing_stations:
                print(
                    f"warning: {festival_id} {year} missing stations: "
                    f"{', '.join(missing_stations)}"
                )

            for festival_day, current_date in enumerate(daterange(start, end), start=1):
                for hour in HOURS:
                    station_counts = {
                            station.station_name: count_for_station_date_hour(
                                station_rows,
                                station.station_name,
                                current_date,
                                hour,
                            )
                            for station in stations
                        }

                    festival_row = base_row(
                        config,
                        current_date,
                        festival_day,
                        hour,
                        nearby_count,
                        nearby_avg_distance,
                    )
                    festival_row.update(
                        {
                            "distance_m": 0,
                            "target_type": "festival",
                            "place_category": "festival_site",
                            "place_name": "",
                            "source_ridership_count": sum(station_counts.values()),
                            "source_year": year,
                            "source_venue": period.venue,
                            "source_stations": "|".join(
                                station.station_name for station in stations
                            ),
                        }
                    )
                    rows.append(festival_row)

                    for station in stations:
                        nearby_row = base_row(
                            config,
                            current_date,
                            festival_day,
                            hour,
                            nearby_count,
                            nearby_avg_distance,
                        )
                        nearby_row.update(
                            {
                                "distance_m": station.distance_m,
                                "target_type": "nearby",
                                "place_category": "교통",
                                "place_name": station.place_name,
                                "source_ridership_count": station_counts[
                                    station.station_name
                                ],
                                "source_year": year,
                                "source_venue": period.venue,
                                "source_stations": station.station_name,
                            }
                        )
                        rows.append(nearby_row)

            metadata_rows.append(
                {
                    "festival_id": festival_id,
                    "festival_name": config.festival_name,
                    "year": year,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "date_basis": period.date_basis,
                    "venue": period.venue,
                    "event_source_page": period.event_source_page,
                    "stations": "|".join(station.station_name for station in stations),
                    "missing_stations": "|".join(missing_stations),
                    "mobility_profile": period.mobility_profile or "",
                    "source_page": SOURCE_PAGE_URL,
                    "source_file": PUBLIC_TRANSIT_FILES[year]["filename"],
                    "matched_raw_rows": len(station_rows),
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["festival_id", "source_year", "date", "hour", "target_type", "distance_m"]
    ).reset_index(drop=True)

    metadata = pd.DataFrame(metadata_rows)
    return df, metadata


def main() -> None:
    raw_paths = download_public_csvs()
    area_activity_paths = download_area_activity_files()
    weather_df = download_weather_data()
    ridership_by_year = {
        year: normalize_ridership(read_public_csv(path), path)
        for year, path in raw_paths.items()
    }
    area_activity_sources = load_area_activity_sources(area_activity_paths)

    mobility_df, mobility_metadata = build_training_rows(ridership_by_year)
    mobility_sources = load_optional_mobility_sources()
    mobility_df = apply_mobility_sources(mobility_df, mobility_sources)
    mobility_df = add_mobility_label_provenance(scale_scores(mobility_df))

    area_proxy_df, area_metadata = build_area_proxy_training_rows(
        area_activity_sources,
        source_hashes={
            name: file_sha256(path)
            for name, path in area_activity_paths.items()
        },
    )
    area_proxy_df = area_proxy_df.rename(
        columns={"source_ridership_count": "source_metro_count"}
    )
    mobility_metadata["data_kind"] = "mobility_proxy"
    training_df = pd.concat(
        [mobility_df, area_proxy_df],
        ignore_index=True,
        sort=False,
    )
    training_df = training_df.sort_values(
        [
            "festival_id",
            "source_year",
            "date",
            "hour",
            "target_type",
            "place_category",
        ],
        kind="stable",
    ).reset_index(drop=True)
    metadata_df = pd.concat(
        [mobility_metadata, area_metadata],
        ignore_index=True,
        sort=False,
    )

    visitor_counts = load_observed_visitor_counts()
    training_df = apply_observed_visitor_counts(training_df, visitor_counts)
    metadata_df = add_visitor_count_metadata(metadata_df, visitor_counts)
    training_df = apply_weather(training_df, weather_df)
    training_df = clear_unobserved_area_proxy_features(training_df)

    metadata_df["weather_source_page"] = WEATHER_SOURCE_PAGE_URL if not weather_df.empty else ""
    metadata_df["weather_station_id"] = BUSAN_ASOS_STATION_ID if not weather_df.empty else ""
    metadata_df["weather_rows"] = len(weather_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    training_df[TRAINING_COLUMNS].to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    metadata_df.to_csv(METADATA_PATH, index=False, encoding="utf-8-sig")
    if not weather_df.empty:
        weather_df.to_csv(WEATHER_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"saved training csv: {OUTPUT_PATH} ({len(training_df):,} rows)")
    print(f"saved metadata csv: {METADATA_PATH} ({len(metadata_df):,} rows)")
    if not weather_df.empty:
        print(f"saved weather csv: {WEATHER_OUTPUT_PATH} ({len(weather_df):,} rows)")


if __name__ == "__main__":
    main()
