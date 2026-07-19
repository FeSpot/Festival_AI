"""Collect Gwangalli daily sensor footfall and calculate festival uplift.

The source reports daily totals for sensor-equipped sections around Namcheon,
Gwangan and Millak.  Because a person can be observed in more than one section,
the values are used as a relative daily validation signal, never as an absolute
festival attendance count.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import requests

from config import PROCESSED_DIR, RAW_DIR


DATASET_ID = "15094452"
SOURCE_PAGE_URL = f"https://www.data.go.kr/data/{DATASET_ID}/fileData.do"
PORTAL_BASE_URL = "https://www.data.go.kr"
HISTORY_URL = f"{PORTAL_BASE_URL}/tcs/dss/selectHistAndCsvData.do"
DETAIL_URL = f"{PORTAL_BASE_URL}/tcs/dss/selectDpkDetailInfo.do"
DOWNLOAD_URL_TEMPLATE = (
    f"{PORTAL_BASE_URL}/cmm/cmm/fileDownload.do"
    "?atchFileId={file_id}&fileDetailSn={detail_sn}&insertDataPrcus=N"
)

RAW_DIR_PATH = RAW_DIR / "footfall" / "gwangalli"
EVENTS_PATH = RAW_DIR_PATH / "events.csv"
DAILY_OUTPUT_PATH = PROCESSED_DIR / "gwangalli_daily_footfall.csv"
UPLIFT_OUTPUT_PATH = PROCESSED_DIR / "gwangalli_event_uplift.csv"

EVENT_REQUIRED_COLUMNS = {
    "festival_id",
    "festival_name",
    "event_date",
    "event_source_page",
}


def discover_monthly_files(session: requests.Session) -> list[dict[str, str]]:
    """Read the portal's public periodic-file list, including months omitted by OpenAPI."""
    page_response = session.get(SOURCE_PAGE_URL, timeout=30)
    page_response.raise_for_status()
    current_match = re.search(
        r'id="publicDataDetailPk"[^>]+value="([^"]+)"',
        page_response.text,
    )
    if not current_match:
        raise RuntimeError(f"Current publicDataDetailPk not found at {SOURCE_PAGE_URL}")
    title_match = re.search(
        r'<meta\s+name="title"\s+property="og:title"\s+content="[^"]*_(\d{8})"',
        page_response.text,
    )
    response = session.get(
        HISTORY_URL,
        params={
            "publicDataPk": DATASET_ID,
            "publicDataDetailPk": current_match.group(1),
        },
        timeout=30,
    )
    response.raise_for_status()
    pattern = re.compile(
        r"fn_fileDataDetail\('(?P<detail_pk>uddi:[^']+)',\s*'[^']+'\)"
        r"[^>]*>[^<]*_(?P<period_end>\d{8})</a>"
    )
    files_by_month: dict[str, dict[str, str]] = {}
    for match in pattern.finditer(response.text):
        period_end = match.group("period_end")
        files_by_month[period_end[:6]] = {
            "source_month": period_end[:6],
            "period_end": period_end,
            "detail_pk": match.group("detail_pk"),
        }
    if title_match:
        current_period_end = title_match.group(1)
        files_by_month[current_period_end[:6]] = {
            "source_month": current_period_end[:6],
            "period_end": current_period_end,
            "detail_pk": current_match.group(1),
        }
    if not files_by_month:
        raise RuntimeError(f"No monthly files found at {HISTORY_URL}")
    return sorted(files_by_month.values(), key=lambda item: item["period_end"])


def cache_path(source_month: str) -> Path:
    return RAW_DIR_PATH / f"gwangalli_{source_month}.csv"


def download_csv(
    session: requests.Session,
    monthly_file: dict[str, str],
    destination: Path,
) -> None:
    detail_response = session.get(
        DETAIL_URL,
        params={"publicDataDetailPk": monthly_file["detail_pk"]},
        timeout=30,
    )
    detail_response.raise_for_status()
    match = re.search(
        r"fn_fileDataDown\('[^']+',\s*'[^']+',\s*'(FILE_[^']+)',"
        r"\s*'(\d+)',\s*'csv'\)",
        detail_response.text,
    )
    if not match:
        raise RuntimeError(
            f"CSV file id not found for {monthly_file['source_month']}"
        )
    download_url = DOWNLOAD_URL_TEMPLATE.format(
        file_id=match.group(1), detail_sn=match.group(2)
    )
    response = session.get(download_url, timeout=60)
    response.raise_for_status()
    if response.content[:100].lstrip().lower().startswith(b"<!doctype html"):
        raise RuntimeError(
            f"Expected CSV but received HTML for {monthly_file['source_month']}"
        )
    destination.write_bytes(response.content)


def read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            result = pd.read_csv(path, encoding=encoding, low_memory=False)
            result.columns = [str(column).strip().lstrip("\ufeff") for column in result.columns]
            return result
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Could not decode {path}: {last_error}")


def collect_raw_months(
    refresh: bool = False,
) -> list[tuple[dict[str, str], pd.DataFrame]]:
    RAW_DIR_PATH.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "festival-congestion-ai/1.0"})
    monthly_files = discover_monthly_files(session)
    collected: list[tuple[dict[str, str], pd.DataFrame]] = []

    for monthly_file in monthly_files:
        path = cache_path(monthly_file["source_month"])
        if path.exists() and path.stat().st_size > 0 and not refresh:
            print(f"skip existing Gwangalli cache: {path}")
        else:
            download_csv(session, monthly_file, path)
            print(f"saved Gwangalli cache: {path}")
        frame = read_csv(path)
        print(f"loaded Gwangalli month: {monthly_file['source_month']} ({len(frame):,} rows)")
        collected.append((monthly_file, frame))

    return collected


def normalize_daily_data(
    collected: list[tuple[dict[str, str], pd.DataFrame]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for monthly_file, observations in collected:
        for observation in observations.to_dict("records"):
            observed_date = pd.to_datetime(observation.get("날짜"), errors="coerce")
            if pd.isna(observed_date):
                continue
            total = pd.to_numeric(observation.get("전체"), errors="coerce")
            sensor_values = [
                pd.to_numeric(value, errors="coerce")
                for key, value in observation.items()
                if key not in {"날짜", "전체"}
            ]
            rows.append(
                {
                    "date": observed_date.date().isoformat(),
                    "day_of_week": int(observed_date.dayofweek),
                    "is_weekend": int(observed_date.dayofweek >= 5),
                    "total_footfall": total,
                    "reported_sensor_count": int(pd.Series(sensor_values).notna().sum()),
                    "source_month": monthly_file["source_month"],
                    "source_detail_pk": monthly_file["detail_pk"],
                    "source_page": SOURCE_PAGE_URL,
                    "possible_section_duplicates": 1,
                }
            )

    if not rows:
        raise RuntimeError("No valid Gwangalli daily observations were collected")

    result = pd.DataFrame(rows)
    result["_month_matches"] = (
        result["date"].str.replace("-", "").str[:6] == result["source_month"]
    )
    result = (
        result.sort_values(["date", "_month_matches", "source_month"])
        .drop_duplicates("date", keep="last")
        .drop(columns="_month_matches")
        .sort_values("date")
        .reset_index(drop=True)
    )
    result["total_footfall"] = pd.to_numeric(
        result["total_footfall"], errors="coerce"
    ).astype("Int64")
    return result


def load_events() -> pd.DataFrame:
    if not EVENTS_PATH.exists():
        raise FileNotFoundError(f"Festival event file not found: {EVENTS_PATH}")
    events = pd.read_csv(EVENTS_PATH, encoding="utf-8-sig")
    missing = sorted(EVENT_REQUIRED_COLUMNS.difference(events.columns))
    if missing:
        raise ValueError(f"{EVENTS_PATH} is missing columns: {missing}")
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    if events["event_date"].isna().any():
        raise ValueError(f"{EVENTS_PATH} contains invalid event_date values")
    return events


def calculate_event_uplift(daily: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Compare each event with non-event dates in the same year/month/weekday."""
    observed = daily.copy()
    observed["date"] = pd.to_datetime(observed["date"])
    observed["total_footfall"] = pd.to_numeric(
        observed["total_footfall"], errors="coerce"
    )
    all_event_dates = set(events["event_date"].dt.normalize())
    output: list[dict[str, object]] = []

    for event in events.to_dict("records"):
        event_date = pd.Timestamp(event["event_date"]).normalize()
        event_match = observed[observed["date"] == event_date]
        event_footfall = (
            float(event_match.iloc[0]["total_footfall"])
            if not event_match.empty and pd.notna(event_match.iloc[0]["total_footfall"])
            else None
        )
        baseline_rows = observed[
            (observed["date"].dt.year == event_date.year)
            & (observed["date"].dt.month == event_date.month)
            & (observed["date"].dt.dayofweek == event_date.dayofweek)
            & (~observed["date"].isin(all_event_dates))
            & observed["total_footfall"].notna()
        ]
        baseline = (
            float(baseline_rows["total_footfall"].median())
            if not baseline_rows.empty
            else None
        )
        net_increase = (
            event_footfall - baseline
            if event_footfall is not None and baseline not in {None, 0}
            else None
        )
        increase_pct = (
            net_increase / baseline * 100
            if net_increase is not None and baseline not in {None, 0}
            else None
        )
        congestion_multiple = (
            event_footfall / baseline
            if event_footfall is not None and baseline not in {None, 0}
            else None
        )
        output.append(
            {
                "festival_id": event["festival_id"],
                "festival_name": event["festival_name"],
                "event_date": event_date.date().isoformat(),
                "event_footfall": event_footfall,
                "baseline_median": baseline,
                "baseline_date_count": len(baseline_rows),
                "net_increase": net_increase,
                "increase_pct": increase_pct,
                "congestion_multiple": congestion_multiple,
                "baseline_rule": "same_year_month_weekday_non_event_median",
                "value_scope": "relative_sensor_footfall_not_attendance",
                "sensor_source_page": SOURCE_PAGE_URL,
                "event_source_page": event["event_source_page"],
            }
        )

    result = pd.DataFrame(output)
    integer_columns = ["event_footfall", "baseline_median", "net_increase"]
    for column in integer_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").round().astype("Int64")
    for column in ["increase_pct", "congestion_multiple"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").round(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download and replace already cached monthly API responses.",
    )
    args = parser.parse_args()

    collected = collect_raw_months(refresh=args.refresh)
    daily = normalize_daily_data(collected)
    events = load_events()
    uplift = calculate_event_uplift(daily, events)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    uplift.to_csv(UPLIFT_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"saved daily footfall: {DAILY_OUTPUT_PATH} ({len(daily):,} rows)")
    print(f"saved event uplift: {UPLIFT_OUTPUT_PATH} ({len(uplift):,} rows)")


if __name__ == "__main__":
    main()
