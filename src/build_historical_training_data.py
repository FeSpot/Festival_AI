"""Build historical festival congestion training data from public CSV files.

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
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote

import pandas as pd
import requests

from config import PROCESSED_DIR, PUBLIC_DATA_SERVICE_KEY, RAW_DIR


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
GWANGALLI_UPLIFT_PATH = PROCESSED_DIR / "gwangalli_event_uplift.csv"
OUTPUT_PATH = PROCESSED_DIR / "historical_training_data.csv"
METADATA_PATH = PROCESSED_DIR / "historical_training_metadata.csv"
WEATHER_OUTPUT_PATH = PROCESSED_DIR / "historical_weather_data.csv"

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
    "source_footfall_event_count",
    "source_footfall_baseline",
    "source_footfall_increase_pct",
    "source_footfall_congestion_multiple",
    "footfall_value_scope",
    "mobility_sources_used",
    "mobility_source_count",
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
MOBILITY_REQUIRED_COLUMNS = {"festival_id", "date", "hour", "count"}
VISITOR_COUNT_REQUIRED_COLUMNS = {
    "festival_id",
    "year",
    "visitor_count",
    "count_scope",
    "source_page",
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


FESTIVALS = {
    "busan_sea_festival": FestivalConfig(
        festival_id="busan_sea_festival",
        festival_name="부산바다축제",
        expected_total_visitors=80000,
        main_event_hour=19,
        temperature=29.0,
        rain_mm=0.0,
        stations=(
            StationProxy("해운대", "해운대역 주변", 420),
            StationProxy("중동", "중동역 주변", 650),
            StationProxy("동백", "동백역 주변", 780),
        ),
    ),
    "busan_rock_festival": FestivalConfig(
        festival_id="busan_rock_festival",
        festival_name="부산국제록페스티벌",
        expected_total_visitors=65000,
        main_event_hour=20,
        temperature=22.0,
        rain_mm=0.0,
        stations=(
            StationProxy("사상", "사상역 주변", 600),
            StationProxy("덕포", "덕포역 주변", 900),
            StationProxy("모라", "모라역 주변", 1100),
        ),
    ),
    "busan_film_festival": FestivalConfig(
        festival_id="busan_film_festival",
        festival_name="부산국제영화제",
        expected_total_visitors=120000,
        main_event_hour=18,
        temperature=21.0,
        rain_mm=0.0,
        stations=(
            StationProxy("센텀시티", "센텀시티역 주변", 250),
            StationProxy("벡스코", "벡스코역 주변", 600),
            StationProxy("동백", "동백역 주변", 1000),
        ),
    ),
    "busan_fireworks_festival": FestivalConfig(
        festival_id="busan_fireworks_festival",
        festival_name="부산불꽃축제",
        expected_total_visitors=1000000,
        main_event_hour=19,
        temperature=14.0,
        rain_mm=0.0,
        stations=(
            StationProxy("금련산", "금련산역 주변", 500),
            StationProxy("광안", "광안역 주변", 850),
        ),
    ),
}

# Date basis:
# - Historical periods can be any length; they are not limited to three days.
# - BIFF dates use the full known festival period.
# - Rock/Sea dates are explicit, editable project assumptions where a complete
#   4-year date table was not present in the public ridership CSV itself.
FESTIVAL_PERIODS = {
    "busan_sea_festival": {
        2022: ("2022-08-01", "2022-08-03", "project_2026_date_shift"),
        2023: ("2023-08-01", "2023-08-03", "project_2026_date_shift"),
        2024: ("2024-08-01", "2024-08-03", "project_2026_date_shift"),
        2025: ("2025-08-01", "2025-08-03", "project_2026_date_shift"),
    },
    "busan_rock_festival": {
        2022: ("2022-10-01", "2022-10-02", "known_2day_event"),
        2023: ("2023-10-07", "2023-10-08", "manual_event_period"),
        2024: ("2024-10-04", "2024-10-06", "manual_event_period"),
        2025: ("2025-09-26", "2025-09-28", "manual_event_period"),
    },
    "busan_film_festival": {
        2022: ("2022-10-05", "2022-10-14", "full_event_period"),
        2023: ("2023-10-04", "2023-10-13", "full_event_period"),
        2024: ("2024-10-02", "2024-10-11", "full_event_period"),
        2025: ("2025-09-17", "2025-09-26", "full_event_period"),
    },
    "busan_fireworks_festival": {
        2022: ("2022-12-17", "2022-12-17", "official_event_date"),
        2023: ("2023-11-04", "2023-11-04", "official_event_date"),
        2024: ("2024-11-09", "2024-11-09", "official_event_date"),
        2025: ("2025-11-15", "2025-11-15", "official_event_date"),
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
        (parse_iso_date(start_text), parse_iso_date(end_text))
        for periods_by_year in FESTIVAL_PERIODS.values()
        for start_text, end_text, _ in periods_by_year.values()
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
        validate="one_to_one",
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


def load_gwangalli_daily_uplift() -> pd.DataFrame:
    """Load observed daily festival uplift without treating it as attendance."""
    required = {
        "festival_id",
        "event_date",
        "event_footfall",
        "baseline_median",
        "net_increase",
        "increase_pct",
        "congestion_multiple",
        "value_scope",
        "sensor_source_page",
    }
    if not GWANGALLI_UPLIFT_PATH.exists():
        print(f"optional Gwangalli uplift source not found: {GWANGALLI_UPLIFT_PATH}")
        return pd.DataFrame(columns=sorted(required))

    result = read_public_csv(GWANGALLI_UPLIFT_PATH).copy()
    missing = sorted(required.difference(result.columns))
    if missing:
        raise ValueError(f"{GWANGALLI_UPLIFT_PATH} is missing columns: {missing}")

    result["festival_id"] = result["festival_id"].astype(str).str.strip()
    result["event_date"] = pd.to_datetime(
        result["event_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    numeric_columns = [
        "event_footfall",
        "baseline_median",
        "net_increase",
        "increase_pct",
        "congestion_multiple",
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    invalid = (
        ~result["festival_id"].isin(FESTIVALS)
        | result["event_date"].isna()
        | result[numeric_columns].isna().any(axis=1)
        | (result["event_footfall"] < 0)
        | (result["baseline_median"] <= 0)
        | (result["net_increase"] < 0)
    )
    if invalid.any():
        bad_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(f"{GWANGALLI_UPLIFT_PATH} has invalid rows: {bad_rows}")
    if result.duplicated(["festival_id", "event_date"]).any():
        raise ValueError(
            f"{GWANGALLI_UPLIFT_PATH} has duplicate festival_id/event_date rows"
        )

    print(
        f"loaded Gwangalli daily uplift: {GWANGALLI_UPLIFT_PATH} "
        f"({len(result):,} rows)"
    )
    return result


def apply_gwangalli_daily_uplift(
    training_df: pd.DataFrame,
    uplift: pd.DataFrame,
) -> pd.DataFrame:
    """Use daily net footfall as a target-calibration channel for festival rows.

    The daily value is repeated across that day's hours. Metro ridership still
    supplies the hourly shape, while the sensor uplift supplies observed daily
    event severity. Nearby-station rows remain metro-only.
    """
    result = training_df.copy()
    audit_columns = [
        "source_footfall_event_count",
        "source_footfall_baseline",
        "source_footfall_increase_pct",
        "source_footfall_congestion_multiple",
        "footfall_value_scope",
    ]
    if uplift.empty:
        for column in audit_columns:
            result[column] = pd.NA if column != "footfall_value_scope" else ""
        return result

    source = uplift.rename(
        columns={
            "event_date": "date",
            "event_footfall": "_daily_event_footfall",
            "baseline_median": "_daily_footfall_baseline",
            "net_increase": "_daily_footfall_net_increase",
            "increase_pct": "_daily_footfall_increase_pct",
            "congestion_multiple": "_daily_footfall_multiple",
            "value_scope": "_daily_footfall_scope",
        }
    )[
        [
            "festival_id",
            "date",
            "_daily_event_footfall",
            "_daily_footfall_baseline",
            "_daily_footfall_net_increase",
            "_daily_footfall_increase_pct",
            "_daily_footfall_multiple",
            "_daily_footfall_scope",
        ]
    ]
    result = result.merge(
        source,
        on=["festival_id", "date"],
        how="left",
        validate="many_to_one",
    )
    festival_rows = (
        (result["target_type"] == "festival")
        & result["_daily_footfall_net_increase"].notna()
    )
    result.loc[festival_rows, "source_footfall_count"] = result.loc[
        festival_rows, "_daily_footfall_net_increase"
    ]
    result["source_footfall_event_count"] = result[
        "_daily_event_footfall"
    ].where(festival_rows)
    result["source_footfall_baseline"] = result[
        "_daily_footfall_baseline"
    ].where(festival_rows)
    result["source_footfall_increase_pct"] = result[
        "_daily_footfall_increase_pct"
    ].where(festival_rows)
    result["source_footfall_congestion_multiple"] = result[
        "_daily_footfall_multiple"
    ].where(festival_rows)
    result["footfall_value_scope"] = result["_daily_footfall_scope"].where(
        festival_rows, ""
    )
    return result.drop(
        columns=[column for column in result.columns if column.startswith("_daily_")]
    )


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


def build_station_alias_map(config: FestivalConfig) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for station in config.stations:
        for name in station.match_names:
            alias_map[name] = station.station_name
    return alias_map


def station_rows_for_period(
    ridership: pd.DataFrame,
    config: FestivalConfig,
    start: date,
    end: date,
) -> pd.DataFrame:
    alias_map = build_station_alias_map(config)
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
    for source_name in MOBILITY_WEIGHTS:
        count_col = f"source_{source_name}_count"
        normalized_col = f"_{source_name}_normalized"
        result[count_col] = pd.to_numeric(result[count_col], errors="coerce")
        group_max = result.groupby(["festival_id", "target_type"])[count_col].transform("max")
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


def build_training_rows(ridership_by_year: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []

    for festival_id, config in FESTIVALS.items():
        nearby_count = len(config.stations)
        nearby_avg_distance = sum(s.distance_m for s in config.stations) / nearby_count

        for year, (start_text, end_text, date_basis) in FESTIVAL_PERIODS[festival_id].items():
            start = parse_iso_date(start_text)
            end = parse_iso_date(end_text)
            ridership = ridership_by_year[year]
            station_rows = station_rows_for_period(ridership, config, start, end)
            present_stations = sorted(station_rows["canonical_station"].dropna().unique())
            missing_stations = [
                station.station_name
                for station in config.stations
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
                        for station in config.stations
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
                            "source_stations": "|".join(
                                station.station_name for station in config.stations
                            ),
                        }
                    )
                    rows.append(festival_row)

                    for station in config.stations:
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
                    "date_basis": date_basis,
                    "stations": "|".join(station.station_name for station in config.stations),
                    "missing_stations": "|".join(missing_stations),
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
    weather_df = download_weather_data()
    ridership_by_year = {
        year: normalize_ridership(read_public_csv(path), path)
        for year, path in raw_paths.items()
    }

    training_df, metadata_df = build_training_rows(ridership_by_year)
    visitor_counts = load_observed_visitor_counts()
    training_df = apply_observed_visitor_counts(training_df, visitor_counts)
    metadata_df = add_visitor_count_metadata(metadata_df, visitor_counts)
    mobility_sources = load_optional_mobility_sources()
    training_df = apply_mobility_sources(training_df, mobility_sources)
    gwangalli_uplift = load_gwangalli_daily_uplift()
    training_df = apply_gwangalli_daily_uplift(training_df, gwangalli_uplift)
    training_df = scale_scores(training_df)
    training_df = apply_weather(training_df, weather_df)

    metadata_df["weather_source_page"] = WEATHER_SOURCE_PAGE_URL if not weather_df.empty else ""
    metadata_df["weather_station_id"] = BUSAN_ASOS_STATION_ID if not weather_df.empty else ""
    metadata_df["weather_rows"] = len(weather_df)
    metadata_df["daily_footfall_source"] = ""
    fireworks_metadata = metadata_df["festival_id"] == "busan_fireworks_festival"
    if not gwangalli_uplift.empty:
        metadata_df.loc[
            fireworks_metadata, "daily_footfall_source"
        ] = GWANGALLI_UPLIFT_PATH.name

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
