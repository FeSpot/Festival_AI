"""Build and load a traceable 1 km Busan bus-stop snapshot.

The source is Busan Metropolitan City's WGS84 bus-stop SHP package.  The
repository intentionally stores only the small, derived 1 km snapshot; rerun
this module with the downloaded ``tl_bus_station_info.shp`` to reproduce it.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct
import unicodedata
from typing import Iterable

import pandas as pd

try:
    from .config import RAW_DIR
except ImportError:
    from config import RAW_DIR


BUS_STOP_SOURCE_URL = "https://www.data.go.kr/data/15084251/fileData.do"
BUS_STOP_SOURCE_DATE = "2025-01-21"
BUS_STOP_SOURCE = "busan_city_bus_stop_shp_20250121"
BUS_PROFILE_SOURCE_DATE = "2023-07-31"
BUS_PROFILE_SOURCE = "bus_boarding_profile_20230731"
BUS_PROFILE_SOURCE_URL = "https://www.data.go.kr/data/15123610/fileData.do"
EARTH_RADIUS_M = 6_371_008.8

RAW_TRANSIT_DIR = RAW_DIR / "transit"
DEFAULT_SOURCE_PATH = (
    RAW_TRANSIT_DIR / "source" / "tl_bus_station_info.shp"
)
DEFAULT_OUTPUT_PATH = (
    RAW_TRANSIT_DIR / "busan_bus_stops_nearby_1km_20250121.csv"
)
DEFAULT_FESTIVAL_MASTER_PATH = RAW_DIR / "festival_master.csv"
DEFAULT_SELECTED_BUS_PATH = RAW_DIR / "mobility" / "bus_source_selected.csv"
DEFAULT_BUS_BOARDING_SOURCE_PATH = (
    RAW_DIR / "mobility" / "source" / "busan_bus_boarding_20230731.csv"
)
DEFAULT_PROFILE_OUTPUT_PATH = (
    RAW_TRANSIT_DIR / "busan_bus_stop_hourly_profiles_20230731.csv"
)

# The saved selected profiles describe these historical venue areas.  In
# particular, the sea-festival rows are Haeundae observations and must never
# be transferred to the current Dadaepo venue.
CURRENT_BUS_PROFILE_BY_FESTIVAL: dict[str, str | None] = {
    "busan_sea_festival": None,
    "busan_rock_festival": "samnak",
    "busan_film_festival": "centum",
}

SNAPSHOT_COLUMNS = [
    "festival_id",
    "festival_name",
    "festival_center_map_x",
    "festival_center_map_y",
    "place_name",
    "category",
    "distance_m",
    "map_x",
    "map_y",
    "transport_type",
    "stop_id",
    "ars_no",
    "stop_type",
    "route_numbers",
    "historical_profile_available",
    "historical_profile_match_basis",
    "historical_profile_source_date",
    "source",
    "source_url",
    "source_date",
    "source_record_number",
    "source_package_sha256",
]

PROFILE_COLUMNS = [
    "festival_id",
    "stop_id",
    "ars_no",
    "place_name",
    "hour",
    "historical_bus_activity_count",
    "historical_bus_profile_score",
    "route_numbers",
    "matched_raw_rows",
    "matched_raw_stop_code_count",
    "name_aggregated",
    "aggregation_scope",
    "normalization_method",
    "normalization_max_activity_count",
    "measurement_type",
    "confidence",
    "source",
    "source_url",
    "source_date",
    "source_file_sha256",
]

PROFILE_LOADER_COLUMNS = [
    "stop_id",
    "hour",
    "historical_bus_profile_score",
    "source",
    "measurement_type",
    "confidence",
    "name_aggregated",
]

LOADER_COLUMNS = [
    "place_name",
    "category",
    "distance_m",
    "map_x",
    "map_y",
    "transport_type",
    "stop_id",
    "ars_no",
    "stop_type",
    "source",
    "route_numbers",
    "historical_profile_available",
]


@dataclass(frozen=True)
class DbfField:
    name: str
    field_type: str
    length: int
    decimal_count: int


@dataclass(frozen=True)
class BusStopRecord:
    source_record_number: int
    stop_id: str
    ars_no: str
    place_name: str
    map_x: float
    map_y: float
    stop_type: str


def haversine_distance_m(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    """Return the WGS84-coordinate great-circle distance in metres."""
    lat1 = math.radians(latitude1)
    lat2 = math.radians(latitude2)
    delta_lat = math.radians(latitude2 - latitude1)
    delta_lon = math.radians(longitude2 - longitude1)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return EARTH_RADIUS_M * 2 * math.atan2(
        math.sqrt(value),
        math.sqrt(1 - value),
    )


def _read_exact(handle, size: int, *, description: str) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise ValueError(f"Truncated {description}: expected {size} bytes")
    return value


def _dbf_encoding(dbf_path: Path) -> str:
    cpg_path = dbf_path.with_suffix(".cpg")
    if not cpg_path.exists():
        return "utf-8"
    encoding = cpg_path.read_text(encoding="ascii", errors="ignore").strip()
    return encoding or "utf-8"


def _read_dbf_records(dbf_path: Path) -> list[dict[str, str] | None]:
    """Read the small dBase subset used by the official bus-stop package."""
    with dbf_path.open("rb") as handle:
        header = _read_exact(handle, 32, description="DBF header")
        record_count = struct.unpack("<I", header[4:8])[0]
        header_length = struct.unpack("<H", header[8:10])[0]
        record_length = struct.unpack("<H", header[10:12])[0]
        if header_length < 33 or record_length < 2:
            raise ValueError("Invalid DBF header lengths")

        fields: list[DbfField] = []
        while True:
            first = _read_exact(
                handle,
                1,
                description="DBF field descriptor",
            )
            if first == b"\r":
                break
            descriptor = first + _read_exact(
                handle,
                31,
                description="DBF field descriptor",
            )
            raw_name = descriptor[:11].split(b"\x00", 1)[0]
            name = raw_name.decode("ascii", errors="strict").strip().lower()
            if not name:
                raise ValueError("DBF contains an unnamed field")
            fields.append(
                DbfField(
                    name=name,
                    field_type=chr(descriptor[11]),
                    length=int(descriptor[16]),
                    decimal_count=int(descriptor[17]),
                )
            )

        if handle.tell() > header_length:
            raise ValueError("DBF field descriptors exceed header length")
        handle.seek(header_length)
        encoding = _dbf_encoding(dbf_path)
        records: list[dict[str, str] | None] = []
        expected_data_length = 1 + sum(field.length for field in fields)
        if expected_data_length != record_length:
            raise ValueError(
                "DBF record length does not match its field descriptors"
            )

        for _ in range(record_count):
            raw_record = _read_exact(
                handle,
                record_length,
                description="DBF record",
            )
            if raw_record[:1] == b"*":
                records.append(None)
                continue
            if raw_record[:1] != b" ":
                raise ValueError("DBF record has an invalid deletion flag")

            record: dict[str, str] = {}
            offset = 1
            for field in fields:
                raw_value = raw_record[offset : offset + field.length]
                offset += field.length
                record[field.name] = raw_value.decode(
                    encoding,
                    errors="strict",
                ).strip()
            records.append(record)
    return records


def _read_shp_points(
    shp_path: Path,
) -> list[tuple[int, float, float] | None]:
    """Read Point records from an ESRI shapefile without optional GIS deps."""
    with shp_path.open("rb") as handle:
        header = _read_exact(handle, 100, description="SHP header")
        if struct.unpack(">i", header[:4])[0] != 9994:
            raise ValueError("Invalid SHP file code")
        if struct.unpack("<i", header[28:32])[0] != 1000:
            raise ValueError("Unsupported SHP version")
        if struct.unpack("<i", header[32:36])[0] != 1:
            raise ValueError("The bus-stop SHP must use Point geometry")

        points: list[tuple[int, float, float] | None] = []
        while True:
            record_header = handle.read(8)
            if not record_header:
                break
            if len(record_header) != 8:
                raise ValueError("Truncated SHP record header")
            record_number, content_words = struct.unpack(
                ">2i",
                record_header,
            )
            content = _read_exact(
                handle,
                content_words * 2,
                description="SHP record",
            )
            if len(content) < 4:
                raise ValueError("SHP record is too short")
            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type == 0:
                points.append(None)
                continue
            if shape_type != 1 or len(content) < 20:
                raise ValueError(
                    f"Unsupported SHP record geometry: {shape_type}"
                )
            map_x, map_y = struct.unpack("<2d", content[4:20])
            points.append((record_number, map_x, map_y))
    return points


def _validate_wgs84(shp_path: Path) -> None:
    prj_path = shp_path.with_suffix(".prj")
    if not prj_path.exists():
        raise FileNotFoundError(f"Missing SHP projection file: {prj_path}")
    projection = prj_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).upper()
    if "WGS_1984" not in projection and "WGS 84" not in projection:
        raise ValueError("Bus-stop SHP must use WGS84 coordinates")


def _source_package_sha256(shp_path: Path) -> str:
    digest = hashlib.sha256()
    found: list[Path] = []
    for suffix in (".cpg", ".dbf", ".prj", ".shp", ".shx"):
        candidate = shp_path.with_suffix(suffix)
        if candidate.exists():
            found.append(candidate)
    if not {".dbf", ".prj", ".shp"}.issubset(
        {path.suffix.lower() for path in found}
    ):
        raise FileNotFoundError("SHP, DBF, and PRJ source files are required")
    for path in found:
        digest.update(path.name.lower().encode("utf-8"))
        digest.update(b"\x00")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def read_bus_stop_shapefile(shp_path: Path) -> list[BusStopRecord]:
    """Load official stop attributes and coordinates with record alignment."""
    shp_path = Path(shp_path)
    dbf_path = shp_path.with_suffix(".dbf")
    if not shp_path.exists():
        raise FileNotFoundError(f"Bus-stop SHP not found: {shp_path}")
    if not dbf_path.exists():
        raise FileNotFoundError(f"Bus-stop DBF not found: {dbf_path}")
    _validate_wgs84(shp_path)

    attributes = _read_dbf_records(dbf_path)
    points = _read_shp_points(shp_path)
    if len(attributes) != len(points):
        raise ValueError(
            "SHP and DBF record counts differ: "
            f"{len(points)} != {len(attributes)}"
        )

    required_fields = {
        "arsno",
        "bstopid",
        "bstopnm",
        "stoptype",
    }
    records: list[BusStopRecord] = []
    for index, (attribute, point) in enumerate(
        zip(attributes, points, strict=True),
        start=1,
    ):
        if attribute is None or point is None:
            continue
        missing = required_fields.difference(attribute)
        if missing:
            raise ValueError(
                f"Bus-stop DBF is missing fields: {sorted(missing)}"
            )
        source_record_number, map_x, map_y = point
        if source_record_number != index:
            raise ValueError(
                "SHP record numbers are not sequential at "
                f"record {index}: {source_record_number}"
            )
        if not (
            math.isfinite(map_x)
            and math.isfinite(map_y)
            and -180 <= map_x <= 180
            and -90 <= map_y <= 90
        ):
            raise ValueError(
                f"Invalid WGS84 coordinates at SHP record {index}"
            )
        place_name = attribute["bstopnm"].strip()
        stop_id = attribute["bstopid"].strip()
        if not place_name or not stop_id:
            continue
        records.append(
            BusStopRecord(
                source_record_number=source_record_number,
                stop_id=stop_id,
                ars_no=attribute["arsno"].strip(),
                place_name=place_name,
                map_x=map_x,
                map_y=map_y,
                stop_type=attribute["stoptype"].strip(),
            )
        )
    return records


_WHITESPACE_PATTERN = re.compile(r"\s+")


def _normalized_stop_name(value: object) -> str:
    normalized = unicodedata.normalize(
        "NFKC",
        str(value or ""),
    ).strip()
    return _WHITESPACE_PATTERN.sub("", normalized)


def _joined_routes(values: Iterable[object]) -> str:
    routes = {
        str(value).strip()
        for value in values
        if str(value).strip() and str(value).strip().lower() != "nan"
    }
    return "|".join(sorted(routes, key=lambda value: value.casefold()))


def load_historical_route_profiles(
    selected_bus_path: Path = DEFAULT_SELECTED_BUS_PATH,
) -> dict[tuple[str, str], str]:
    """Return only profiles valid for each festival's current venue."""
    selected_bus_path = Path(selected_bus_path)
    if not selected_bus_path.exists():
        return {}
    selected = pd.read_csv(
        selected_bus_path,
        encoding="utf-8-sig",
        dtype=str,
        low_memory=False,
    )
    required = {
        "festival_id",
        "mobility_profile",
        "노선번호",
        "정류장명",
    }
    missing = required.difference(selected.columns)
    if missing:
        raise ValueError(
            f"{selected_bus_path} is missing columns: {sorted(missing)}"
        )

    route_profiles: dict[tuple[str, str], str] = {}
    for festival_id, allowed_profile in (
        CURRENT_BUS_PROFILE_BY_FESTIVAL.items()
    ):
        if allowed_profile is None:
            continue
        valid = selected[
            selected["festival_id"].eq(festival_id)
            & selected["mobility_profile"].eq(allowed_profile)
        ].copy()
        if valid.empty:
            continue
        valid["_normalized_stop_name"] = valid["정류장명"].map(
            _normalized_stop_name
        )
        for stop_name, rows in valid.groupby(
            "_normalized_stop_name",
            sort=True,
        ):
            if not stop_name:
                continue
            route_profiles[(festival_id, stop_name)] = _joined_routes(
                rows["노선번호"]
            )
    return route_profiles


def _load_festival_centers(
    festival_master_path: Path,
) -> pd.DataFrame:
    festivals = pd.read_csv(
        festival_master_path,
        encoding="utf-8-sig",
        dtype={"festival_id": str},
    )
    required = {
        "festival_id",
        "festival_name",
        "map_x",
        "map_y",
    }
    missing = required.difference(festivals.columns)
    if missing:
        raise ValueError(
            f"{festival_master_path} is missing columns: {sorted(missing)}"
        )
    result = festivals[list(required)].copy()
    result["map_x"] = pd.to_numeric(result["map_x"], errors="coerce")
    result["map_y"] = pd.to_numeric(result["map_y"], errors="coerce")
    invalid = (
        result["festival_id"].fillna("").str.strip().eq("")
        | result["festival_name"].fillna("").str.strip().eq("")
        | result["map_x"].isna()
        | result["map_y"].isna()
        | ~result["map_x"].between(-180, 180)
        | ~result["map_y"].between(-90, 90)
    )
    if invalid.any():
        bad_rows = (result.index[invalid] + 2).tolist()
        raise ValueError(
            f"{festival_master_path} has invalid festival rows: {bad_rows}"
        )
    if result["festival_id"].duplicated().any():
        raise ValueError("festival_master contains duplicate festival_id")
    return result.sort_values("festival_id", kind="stable")


def build_bus_stop_snapshot(
    shp_path: Path,
    *,
    festival_master_path: Path = DEFAULT_FESTIVAL_MASTER_PATH,
    selected_bus_path: Path = DEFAULT_SELECTED_BUS_PATH,
    radius_m: float = 1000.0,
) -> pd.DataFrame:
    """Build a deterministic per-festival snapshot from the official SHP."""
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be a positive finite number")
    shp_path = Path(shp_path)
    stops = read_bus_stop_shapefile(shp_path)
    festivals = _load_festival_centers(Path(festival_master_path))
    route_profiles = load_historical_route_profiles(
        Path(selected_bus_path)
    )
    source_sha256 = _source_package_sha256(shp_path)

    rows: list[dict[str, object]] = []
    for festival in festivals.itertuples(index=False):
        festival_id = str(festival.festival_id).strip()
        center_map_x = float(festival.map_x)
        center_map_y = float(festival.map_y)
        for stop in stops:
            distance_m = haversine_distance_m(
                center_map_y,
                center_map_x,
                stop.map_y,
                stop.map_x,
            )
            if distance_m > radius_m:
                continue
            profile_key = (
                festival_id,
                _normalized_stop_name(stop.place_name),
            )
            routes = route_profiles.get(profile_key, "")
            profile_available = bool(routes)
            rows.append(
                {
                    "festival_id": festival_id,
                    "festival_name": str(festival.festival_name).strip(),
                    "festival_center_map_x": center_map_x,
                    "festival_center_map_y": center_map_y,
                    "place_name": stop.place_name,
                    "category": "버스정류장",
                    "distance_m": round(distance_m, 1),
                    "map_x": stop.map_x,
                    "map_y": stop.map_y,
                    "transport_type": "bus_stop",
                    "stop_id": stop.stop_id,
                    "ars_no": stop.ars_no,
                    "stop_type": stop.stop_type,
                    "route_numbers": routes,
                    "historical_profile_available": profile_available,
                    "historical_profile_match_basis": (
                        "selected_historical_venue_profile"
                        if profile_available
                        else ""
                    ),
                    "historical_profile_source_date": (
                        BUS_PROFILE_SOURCE_DATE
                        if profile_available
                        else ""
                    ),
                    "source": BUS_STOP_SOURCE,
                    "source_url": BUS_STOP_SOURCE_URL,
                    "source_date": BUS_STOP_SOURCE_DATE,
                    "source_record_number": stop.source_record_number,
                    "source_package_sha256": source_sha256,
                }
            )

    snapshot = pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS)
    if snapshot.empty:
        return snapshot
    return snapshot.sort_values(
        ["festival_id", "distance_m", "stop_id"],
        kind="stable",
    ).reset_index(drop=True)


_BUS_TIME_COLUMN_PATTERN = re.compile(
    r"^(오전|오후)(\d{1,2})시(00|30)분_"
    r"(승차건수\(선탑_후탑\)|하차건수|승차합계)$"
)


def _bus_time_columns(
    columns: Iterable[object],
) -> dict[int, list[str]]:
    by_hour = {hour: [] for hour in range(24)}
    for value in columns:
        column = str(value)
        match = _BUS_TIME_COLUMN_PATTERN.match(column)
        if not match:
            continue
        period, raw_hour, _minute, _measurement = match.groups()
        hour = int(raw_hour) % 12
        if period == "오후":
            hour += 12
        by_hour[hour].append(column)
    missing_hours = [
        hour
        for hour, hour_columns in by_hour.items()
        if not hour_columns
    ]
    if missing_hours:
        raise ValueError(
            "Bus boarding source has no activity columns for hours: "
            f"{missing_hours}"
        )
    return by_hour


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_historical_bus_profiles(
    snapshot: pd.DataFrame,
    boarding_source_path: Path = DEFAULT_BUS_BOARDING_SOURCE_PATH,
) -> pd.DataFrame:
    """Match local stops to the full-city one-day boarding profile by name.

    All route directions sharing an exact normalized stop name are aggregated,
    and every official point with that name receives the same hourly profile.
    Scores use a per-festival matched-name/hour maximum so they compare stop
    activity within the same festival area.  They are not live occupancy.
    """
    boarding_source_path = Path(boarding_source_path)
    if not boarding_source_path.exists():
        raise FileNotFoundError(
            f"Bus boarding source not found: {boarding_source_path}"
        )
    required_snapshot = {
        "festival_id",
        "stop_id",
        "ars_no",
        "place_name",
    }
    missing_snapshot = required_snapshot.difference(snapshot.columns)
    if missing_snapshot:
        raise ValueError(
            "Bus-stop snapshot is missing columns: "
            f"{sorted(missing_snapshot)}"
        )

    raw = pd.read_csv(
        boarding_source_path,
        encoding="cp949",
        low_memory=False,
        dtype={
            "노선번호": str,
            "정류장코드": str,
            "정류장명": str,
        },
    )
    required_raw = {"노선번호", "정류장코드", "정류장명"}
    missing_raw = required_raw.difference(raw.columns)
    if missing_raw:
        raise ValueError(
            f"{boarding_source_path} is missing columns: "
            f"{sorted(missing_raw)}"
        )
    time_columns = _bus_time_columns(raw.columns)
    raw["_normalized_stop_name"] = raw["정류장명"].map(
        _normalized_stop_name
    )
    snapshot_names = {
        _normalized_stop_name(name)
        for name in snapshot["place_name"]
        if _normalized_stop_name(name)
    }
    matched_raw = raw[
        raw["_normalized_stop_name"].isin(snapshot_names)
    ].copy()
    if matched_raw.empty:
        return pd.DataFrame(columns=PROFILE_COLUMNS)

    matched_raw["_raw_row_count"] = 1
    metadata_by_name: dict[str, dict[str, object]] = {}
    for stop_name, rows in matched_raw.groupby(
        "_normalized_stop_name",
        sort=True,
    ):
        metadata_by_name[stop_name] = {
            "route_numbers": _joined_routes(rows["노선번호"]),
            "matched_raw_rows": int(len(rows)),
            "matched_raw_stop_code_count": int(
                rows["정류장코드"].fillna("").astype(str).nunique()
            ),
        }

    activity_by_name_hour: dict[tuple[str, int], float] = {}
    for hour, hour_columns in time_columns.items():
        numeric = matched_raw[hour_columns].apply(
            pd.to_numeric,
            errors="coerce",
        ).fillna(0)
        row_activity = numeric.sum(axis=1)
        grouped = row_activity.groupby(
            matched_raw["_normalized_stop_name"]
        ).sum()
        for stop_name, count in grouped.items():
            activity_by_name_hour[(str(stop_name), hour)] = float(
                count
            )

    source_file_sha256 = _file_sha256(boarding_source_path)
    unique_name_hour_rows: list[dict[str, object]] = []
    snapshot_with_names = snapshot.copy()
    snapshot_with_names["normalized_stop_name"] = snapshot_with_names[
        "place_name"
    ].map(_normalized_stop_name)
    for festival_id, festival_stops in snapshot_with_names.groupby(
        "festival_id",
        sort=True,
    ):
        matched_names = sorted(
            {
                stop_name
                for stop_name in festival_stops[
                    "normalized_stop_name"
                ]
                if (stop_name, 0) in activity_by_name_hour
            }
        )
        if not matched_names:
            continue
        max_activity = max(
            activity_by_name_hour[(stop_name, hour)]
            for stop_name in matched_names
            for hour in range(24)
        )
        if max_activity <= 0:
            continue
        for stop in festival_stops.itertuples(index=False):
            stop_name = str(stop.normalized_stop_name)
            if stop_name not in matched_names:
                continue
            metadata = metadata_by_name[stop_name]
            for hour in range(24):
                count = activity_by_name_hour[(stop_name, hour)]
                unique_name_hour_rows.append(
                    {
                        "festival_id": str(festival_id),
                        "stop_id": str(stop.stop_id),
                        "ars_no": str(stop.ars_no),
                        "place_name": str(stop.place_name),
                        "hour": hour,
                        "historical_bus_activity_count": round(
                            count,
                            1,
                        ),
                        "historical_bus_profile_score": round(
                            count / max_activity * 100,
                            1,
                        ),
                        "route_numbers": metadata["route_numbers"],
                        "matched_raw_rows": metadata[
                            "matched_raw_rows"
                        ],
                        "matched_raw_stop_code_count": metadata[
                            "matched_raw_stop_code_count"
                        ],
                        "name_aggregated": True,
                        "aggregation_scope": (
                            "exact_normalized_stop_name_all_directions"
                        ),
                        "normalization_method": (
                            "festival_matched_stop_name_hour_max_0_100"
                        ),
                        "normalization_max_activity_count": round(
                            max_activity,
                            1,
                        ),
                        "measurement_type": "proxy",
                        "confidence": "low",
                        "source": BUS_PROFILE_SOURCE,
                        "source_url": BUS_PROFILE_SOURCE_URL,
                        "source_date": BUS_PROFILE_SOURCE_DATE,
                        "source_file_sha256": source_file_sha256,
                    }
                )

    profiles = pd.DataFrame(
        unique_name_hour_rows,
        columns=PROFILE_COLUMNS,
    )
    if profiles.empty:
        return profiles
    duplicate_keys = profiles.duplicated(
        ["festival_id", "stop_id", "hour"],
        keep=False,
    )
    if duplicate_keys.any():
        raise ValueError(
            "Historical bus profiles contain duplicate "
            "festival_id+stop_id+hour keys"
        )
    return profiles.sort_values(
        ["festival_id", "stop_id", "hour"],
        kind="stable",
    ).reset_index(drop=True)


def apply_full_profile_availability(
    snapshot: pd.DataFrame,
    profiles: pd.DataFrame,
) -> pd.DataFrame:
    """Reflect full-city exact-name matches in the location snapshot."""
    result = snapshot.copy()
    if profiles.empty:
        return result
    profile_metadata = (
        profiles.sort_values("hour", kind="stable")
        .drop_duplicates(["festival_id", "stop_id"])
        .set_index(["festival_id", "stop_id"])
    )
    for index, row in result.iterrows():
        key = (str(row["festival_id"]), str(row["stop_id"]))
        if key not in profile_metadata.index:
            continue
        metadata = profile_metadata.loc[key]
        result.at[index, "route_numbers"] = metadata["route_numbers"]
        result.at[index, "historical_profile_available"] = True
        result.at[index, "historical_profile_match_basis"] = (
            "full_city_raw_exact_local_stop_name"
        )
        result.at[index, "historical_profile_source_date"] = (
            BUS_PROFILE_SOURCE_DATE
        )
    return result


def write_historical_bus_profiles(
    profiles: pd.DataFrame,
    output_path: Path = DEFAULT_PROFILE_OUTPUT_PATH,
) -> None:
    missing = set(PROFILE_COLUMNS).difference(profiles.columns)
    if missing:
        raise ValueError(
            f"Historical profiles are missing columns: {sorted(missing)}"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profiles[PROFILE_COLUMNS].to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
        float_format="%.10g",
    )


def load_bus_stop_hourly_profiles(
    festival_id: str,
    *,
    hour: int | None = None,
    profile_path: Path = DEFAULT_PROFILE_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load historical bus-only proxy scores for one festival and hour."""
    if hour is not None and (
        isinstance(hour, bool)
        or not isinstance(hour, int)
        or not 0 <= hour <= 23
    ):
        raise ValueError("hour must be an integer from 0 to 23")
    profile_path = Path(profile_path)
    if not profile_path.exists():
        raise FileNotFoundError(
            "Historical bus profile snapshot not found. Run "
            "`python -m src.collect_bus_stops --shapefile <path>` first: "
            f"{profile_path}"
        )
    profiles = pd.read_csv(
        profile_path,
        encoding="utf-8-sig",
        dtype={
            "festival_id": str,
            "stop_id": str,
            "source": str,
            "measurement_type": str,
            "confidence": str,
            "name_aggregated": str,
        },
        keep_default_na=False,
    )
    missing = set(PROFILE_COLUMNS).difference(profiles.columns)
    if missing:
        raise ValueError(
            f"{profile_path} is missing columns: {sorted(missing)}"
        )
    known_festival_ids = set(profiles["festival_id"])
    if festival_id not in known_festival_ids:
        known = ", ".join(sorted(known_festival_ids))
        raise ValueError(
            f"Unknown festival_id in bus profile: {festival_id}. "
            f"Known IDs: {known}"
        )
    result = profiles[profiles["festival_id"].eq(festival_id)].copy()
    result["hour"] = pd.to_numeric(result["hour"], errors="coerce")
    result["historical_bus_profile_score"] = pd.to_numeric(
        result["historical_bus_profile_score"],
        errors="coerce",
    )
    result["name_aggregated"] = result["name_aggregated"].map(
        _parse_csv_bool
    )
    invalid = (
        result["hour"].isna()
        | ~result["hour"].between(0, 23)
        | result["historical_bus_profile_score"].isna()
        | ~result["historical_bus_profile_score"].between(0, 100)
        | result["stop_id"].str.strip().eq("")
        | ~result["source"].eq(BUS_PROFILE_SOURCE)
        | ~result["measurement_type"].eq("proxy")
        | ~result["confidence"].eq("low")
        | ~result["name_aggregated"]
    )
    if invalid.any():
        source_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(
            f"{profile_path} has invalid bus profile rows: {source_rows}"
        )
    if hour is not None:
        result = result[result["hour"].eq(hour)].copy()
    duplicate_keys = result.duplicated(["stop_id", "hour"], keep=False)
    if duplicate_keys.any():
        raise ValueError(
            f"{profile_path} has duplicate stop_id+hour rows"
        )
    result["hour"] = result["hour"].astype(int)
    return result[PROFILE_LOADER_COLUMNS].sort_values(
        ["stop_id", "hour"],
        kind="stable",
    ).reset_index(drop=True)


def lookup_bus_stop_hourly_profile(
    festival_id: str,
    stop_id: str,
    hour: int,
    *,
    profile_path: Path = DEFAULT_PROFILE_OUTPUT_PATH,
) -> dict[str, object] | None:
    """Return the bus-only proxy for a stop/hour, or None when unmatched."""
    normalized_stop_id = str(stop_id).strip()
    if not normalized_stop_id:
        raise ValueError("stop_id is required")
    profiles = load_bus_stop_hourly_profiles(
        festival_id,
        hour=hour,
        profile_path=profile_path,
    )
    matched = profiles[profiles["stop_id"].eq(normalized_stop_id)]
    if matched.empty:
        return None
    if len(matched) != 1:
        raise ValueError(
            "Historical bus profile lookup returned duplicate rows"
        )
    return matched.iloc[0].to_dict()


def attach_bus_stop_hourly_profiles(
    stops: pd.DataFrame,
    festival_id: str,
    hour: int,
    *,
    profile_path: Path = DEFAULT_PROFILE_OUTPUT_PATH,
) -> pd.DataFrame:
    """Attach scores by stop_id while leaving unmatched stops scoreless."""
    if "stop_id" not in stops.columns:
        raise ValueError("Bus-stop frame must contain stop_id")
    result = stops.copy()
    result["stop_id"] = result["stop_id"].fillna("").astype(str)
    profiles = load_bus_stop_hourly_profiles(
        festival_id,
        hour=hour,
        profile_path=profile_path,
    ).rename(
        columns={
            "source": "historical_bus_profile_source",
            "measurement_type": (
                "historical_bus_profile_measurement_type"
            ),
            "confidence": "historical_bus_profile_confidence",
            "name_aggregated": (
                "historical_bus_profile_name_aggregated"
            ),
        }
    )
    profiles = profiles.drop(columns="hour")
    return result.merge(
        profiles,
        on="stop_id",
        how="left",
        validate="many_to_one",
    )


def attach_bus_stop_profiles_to_prediction_rows(
    rows: pd.DataFrame,
    festival_id: str,
    *,
    profile_path: Path = DEFAULT_PROFILE_OUTPUT_PATH,
) -> pd.DataFrame:
    """Attach each prediction row's stop_id+hour historical bus proxy.

    Only ``transport_type=bus_stop`` rows are eligible.  The merge is
    many-to-one, and the input row count, order, and index are preserved.
    """
    required = {"stop_id", "hour", "transport_type"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(
            f"Prediction rows are missing columns: {sorted(missing)}"
        )
    result = rows.copy()
    output_columns = {
        "historical_bus_profile_score": float("nan"),
        "historical_bus_profile_source": pd.NA,
        "historical_bus_profile_measurement_type": pd.NA,
        "historical_bus_profile_confidence": pd.NA,
        "historical_bus_profile_name_aggregated": pd.NA,
    }
    for column, default in output_columns.items():
        result[column] = default

    bus_mask = (
        result["transport_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("bus_stop")
    )
    if not bus_mask.any():
        return result

    profiles = load_bus_stop_hourly_profiles(
        festival_id,
        profile_path=profile_path,
    ).rename(
        columns={
            "source": "historical_bus_profile_source",
            "measurement_type": (
                "historical_bus_profile_measurement_type"
            ),
            "confidence": "historical_bus_profile_confidence",
            "name_aggregated": (
                "historical_bus_profile_name_aggregated"
            ),
        }
    )
    profiles["_profile_hour"] = profiles["hour"].astype("Int64")
    profiles = profiles.drop(columns="hour")

    candidates = result.loc[
        bus_mask,
        ["stop_id", "hour"],
    ].copy()
    candidates["_profile_row_position"] = [
        position
        for position, eligible in enumerate(bus_mask)
        if eligible
    ]
    candidates["stop_id"] = (
        candidates["stop_id"].fillna("").astype(str).str.strip()
    )
    candidates["_profile_hour"] = pd.to_numeric(
        candidates["hour"],
        errors="coerce",
    ).astype("Int64")
    candidates = candidates.drop(columns="hour").merge(
        profiles,
        on=["stop_id", "_profile_hour"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    attach_columns = list(output_columns)
    for column in attach_columns:
        values_by_position = candidates.set_index(
            "_profile_row_position"
        )[column]
        for position, value in values_by_position.items():
            result.iloc[
                int(position),
                result.columns.get_loc(column),
            ] = value
    return result


def write_bus_stop_snapshot(
    snapshot: pd.DataFrame,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> None:
    missing = set(SNAPSHOT_COLUMNS).difference(snapshot.columns)
    if missing:
        raise ValueError(
            f"Snapshot is missing columns: {sorted(missing)}"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot[SNAPSHOT_COLUMNS].to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
        float_format="%.10g",
    )


def _parse_csv_bool(value: object) -> bool:
    normalized = str(value or "").strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def load_bus_stops_for_festival(
    festival_id: str,
    snapshot_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load the normalized 1 km bus-stop frame for one festival."""
    snapshot_path = Path(snapshot_path)
    if not snapshot_path.exists():
        raise FileNotFoundError(
            "Bus-stop snapshot not found. Run "
            "`python -m src.collect_bus_stops --shapefile <path>` first: "
            f"{snapshot_path}"
        )
    snapshot = pd.read_csv(
        snapshot_path,
        encoding="utf-8-sig",
        dtype={
            "festival_id": str,
            "place_name": str,
            "category": str,
            "transport_type": str,
            "stop_id": str,
            "ars_no": str,
            "stop_type": str,
            "source": str,
            "route_numbers": str,
            "historical_profile_available": str,
        },
        keep_default_na=False,
    )
    missing = set(SNAPSHOT_COLUMNS).difference(snapshot.columns)
    if missing:
        raise ValueError(
            f"{snapshot_path} is missing columns: {sorted(missing)}"
        )
    known_festival_ids = set(snapshot["festival_id"])
    if festival_id not in known_festival_ids:
        known = ", ".join(sorted(known_festival_ids))
        raise ValueError(
            f"Unknown festival_id in bus-stop snapshot: {festival_id}. "
            f"Known IDs: {known}"
        )

    result = snapshot[snapshot["festival_id"].eq(festival_id)].copy()
    for column in ("distance_m", "map_x", "map_y"):
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )
    invalid = (
        result["distance_m"].isna()
        | ~result["distance_m"].between(0, 1000)
        | result["map_x"].isna()
        | ~result["map_x"].between(-180, 180)
        | result["map_y"].isna()
        | ~result["map_y"].between(-90, 90)
        | result["place_name"].str.strip().eq("")
        | result["stop_id"].str.strip().eq("")
        | ~result["category"].eq("버스정류장")
        | ~result["transport_type"].eq("bus_stop")
        | ~result["source"].eq(BUS_STOP_SOURCE)
    )
    if invalid.any():
        source_rows = (result.index[invalid] + 2).tolist()[:10]
        raise ValueError(
            f"{snapshot_path} has invalid bus-stop rows: {source_rows}"
        )
    result["historical_profile_available"] = result[
        "historical_profile_available"
    ].map(_parse_csv_bool)
    result["route_numbers"] = result["route_numbers"].fillna("").astype(str)
    if (
        result["historical_profile_available"]
        & result["route_numbers"].str.strip().eq("")
    ).any():
        raise ValueError(
            "A historical-profile bus stop is missing route_numbers"
        )
    sea_legacy_transfer = (
        snapshot.loc[
            snapshot["festival_id"].eq("busan_sea_festival"),
            "historical_profile_match_basis",
        ]
        .astype(str)
        .eq("selected_historical_venue_profile")
    )
    if festival_id == "busan_sea_festival" and sea_legacy_transfer.any():
        raise ValueError(
            "Haeundae bus history cannot be transferred to current Dadaepo"
        )
    return result[LOADER_COLUMNS].sort_values(
        ["distance_m", "stop_id"],
        kind="stable",
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the official Busan bus-stop 1 km snapshot.",
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help="Path to tl_bus_station_info.shp",
    )
    parser.add_argument(
        "--festival-master",
        type=Path,
        default=DEFAULT_FESTIVAL_MASTER_PATH,
    )
    parser.add_argument(
        "--selected-bus",
        type=Path,
        default=DEFAULT_SELECTED_BUS_PATH,
    )
    parser.add_argument(
        "--boarding-source",
        type=Path,
        default=DEFAULT_BUS_BOARDING_SOURCE_PATH,
        help="Full-city 2023-07-31 route/stop boarding CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    parser.add_argument(
        "--profile-output",
        type=Path,
        default=DEFAULT_PROFILE_OUTPUT_PATH,
    )
    parser.add_argument(
        "--radius-m",
        type=float,
        default=1000.0,
    )
    args = parser.parse_args(argv)

    snapshot = build_bus_stop_snapshot(
        args.shapefile,
        festival_master_path=args.festival_master,
        selected_bus_path=args.selected_bus,
        radius_m=args.radius_m,
    )
    profiles = build_historical_bus_profiles(
        snapshot,
        args.boarding_source,
    )
    snapshot = apply_full_profile_availability(snapshot, profiles)
    write_historical_bus_profiles(profiles, args.profile_output)
    write_bus_stop_snapshot(snapshot, args.output)
    counts = snapshot.groupby("festival_id").size().to_dict()
    history_counts = (
        snapshot[snapshot["historical_profile_available"]]
        .groupby("festival_id")
        .size()
        .to_dict()
    )
    print(f"saved bus-stop snapshot: {args.output} ({len(snapshot):,} rows)")
    print(
        "saved bus hourly profiles: "
        f"{args.profile_output} ({len(profiles):,} rows)"
    )
    print(f"nearby stop counts: {counts}")
    print(f"historical-profile matches: {history_counts}")


if __name__ == "__main__":
    main()
