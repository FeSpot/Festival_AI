from __future__ import annotations

import csv
from pathlib import Path
import struct

import pandas as pd
import pytest

from src import collect_bus_stops


def _field_descriptor(
    name: str,
    field_type: str,
    length: int,
    decimals: int = 0,
) -> bytes:
    descriptor = bytearray(32)
    encoded_name = name.encode("ascii")
    descriptor[: len(encoded_name)] = encoded_name
    descriptor[11] = ord(field_type)
    descriptor[16] = length
    descriptor[17] = decimals
    return bytes(descriptor)


def _dbf_value(value: object, field_type: str, length: int) -> bytes:
    text = str(value)
    if field_type == "N":
        return text.rjust(length).encode("utf-8")
    encoded = text.encode("utf-8")
    return encoded.ljust(length, b" ")


def _write_point_shapefile(
    path: Path,
    records: list[dict[str, object]],
) -> None:
    fields = [
        ("arsno", "C", 10, 0),
        ("bstopid", "N", 10, 0),
        ("bstopnm", "C", 80, 0),
        ("gpsx", "N", 24, 15),
        ("gpsy", "N", 24, 15),
        ("stoptype", "C", 20, 0),
    ]
    record_length = 1 + sum(field[2] for field in fields)
    header_length = 32 + len(fields) * 32 + 1
    dbf_header = bytearray(32)
    dbf_header[0] = 3
    dbf_header[4:8] = struct.pack("<I", len(records))
    dbf_header[8:10] = struct.pack("<H", header_length)
    dbf_header[10:12] = struct.pack("<H", record_length)
    dbf_body = bytearray(dbf_header)
    for field in fields:
        dbf_body.extend(_field_descriptor(*field))
    dbf_body.extend(b"\r")
    for record in records:
        dbf_body.extend(b" ")
        for name, field_type, length, _ in fields:
            dbf_body.extend(
                _dbf_value(record[name], field_type, length)
            )
    dbf_body.extend(b"\x1a")
    path.with_suffix(".dbf").write_bytes(bytes(dbf_body))
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    path.with_suffix(".prj").write_text(
        'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984"]]',
        encoding="utf-8",
    )

    contents = [
        struct.pack(
            "<i2d",
            1,
            float(record["gpsx"]),
            float(record["gpsy"]),
        )
        for record in records
    ]
    file_length_bytes = 100 + sum(8 + len(content) for content in contents)
    x_values = [float(record["gpsx"]) for record in records]
    y_values = [float(record["gpsy"]) for record in records]
    header = bytearray(100)
    header[:4] = struct.pack(">i", 9994)
    header[24:28] = struct.pack(">i", file_length_bytes // 2)
    header[28:32] = struct.pack("<i", 1000)
    header[32:36] = struct.pack("<i", 1)
    header[36:68] = struct.pack(
        "<4d",
        min(x_values),
        min(y_values),
        max(x_values),
        max(y_values),
    )
    shp_body = bytearray(header)
    for record_number, content in enumerate(contents, start=1):
        shp_body.extend(
            struct.pack(">2i", record_number, len(content) // 2)
        )
        shp_body.extend(content)
    path.write_bytes(bytes(shp_body))
    path.with_suffix(".shx").write_bytes(b"fixture-index")


def _write_festival_master(path: Path) -> None:
    pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "map_x": 128.9680,
                "map_y": 35.0464,
            },
            {
                "festival_id": "busan_rock_festival",
                "festival_name": "부산국제록페스티벌",
                "map_x": 128.9732,
                "map_y": 35.1691,
            },
            {
                "festival_id": "busan_film_festival",
                "festival_name": "부산국제영화제",
                "map_x": 129.1272,
                "map_y": 35.1712,
            },
        ]
    ).to_csv(path, index=False, encoding="utf-8-sig")


def _write_selected_bus(path: Path) -> None:
    pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "mobility_profile": "haeundae",
                "노선번호": "1003",
                "정류장명": "다대포 테스트",
            },
            {
                "festival_id": "busan_rock_festival",
                "mobility_profile": "samnak",
                "노선번호": "123",
                "정류장명": "삼락 테스트",
            },
            {
                "festival_id": "busan_rock_festival",
                "mobility_profile": "samnak",
                "노선번호": "33",
                "정류장명": "삼락 테스트",
            },
            {
                "festival_id": "busan_film_festival",
                "mobility_profile": "centum",
                "노선번호": "5-1",
                "정류장명": "센텀 테스트",
            },
        ]
    ).to_csv(path, index=False, encoding="utf-8-sig")


def _write_full_boarding_source(path: Path) -> None:
    rows = []
    for stop_name, stop_code, route, activity in (
        ("다대포 테스트", "2600001", "11", 10),
        ("다대포 테스트", "2600002", "96", 15),
        ("삼락 테스트", "2600003", "123", 20),
        ("센텀 테스트", "2600004", "5-1", 40),
        ("매칭 안 됨", "2600005", "999", 1000),
    ):
        row = {
            "노선번호": route,
            "정류장순서": "1",
            "정류장코드": stop_code,
            "정류장명": stop_name,
        }
        for hour in range(24):
            period = "오전" if hour < 12 else "오후"
            display_hour = hour % 12 or 12
            for minute in ("00", "30"):
                row[
                    f"{period}{display_hour}시{minute}분_"
                    "승차건수(선탑_후탑)"
                ] = activity if hour == 18 and minute == "00" else 0
                row[
                    f"{period}{display_hour}시{minute}분_하차건수"
                ] = 0
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="cp949")


def test_build_snapshot_filters_radius_and_blocks_haeundae_transfer(
    tmp_path: Path,
) -> None:
    shp_path = tmp_path / "tl_bus_station_info.shp"
    _write_point_shapefile(
        shp_path,
        [
            {
                "arsno": "10001",
                "bstopid": "500000001",
                "bstopnm": "다대포 테스트",
                "gpsx": 128.9681,
                "gpsy": 35.0465,
                "stoptype": "일반",
            },
            {
                "arsno": "20001",
                "bstopid": "500000002",
                "bstopnm": "삼락 테스트",
                "gpsx": 128.9733,
                "gpsy": 35.1692,
                "stoptype": "일반",
            },
            {
                "arsno": "30001",
                "bstopid": "500000003",
                "bstopnm": "센텀 테스트",
                "gpsx": 129.1273,
                "gpsy": 35.1713,
                "stoptype": "마을",
            },
            {
                "arsno": "99999",
                "bstopid": "500000004",
                "bstopnm": "반경 밖",
                "gpsx": 129.5,
                "gpsy": 35.5,
                "stoptype": "일반",
            },
        ],
    )
    festival_master = tmp_path / "festival_master.csv"
    selected_bus = tmp_path / "bus_source_selected.csv"
    _write_festival_master(festival_master)
    _write_selected_bus(selected_bus)

    snapshot = collect_bus_stops.build_bus_stop_snapshot(
        shp_path,
        festival_master_path=festival_master,
        selected_bus_path=selected_bus,
    )

    assert len(snapshot) == 3
    sea = snapshot[
        snapshot["festival_id"].eq("busan_sea_festival")
    ].iloc[0]
    assert sea["place_name"] == "다대포 테스트"
    assert sea["route_numbers"] == ""
    assert bool(sea["historical_profile_available"]) is False
    assert sea["historical_profile_match_basis"] == ""
    assert sea["historical_profile_source_date"] == ""

    rock = snapshot[
        snapshot["festival_id"].eq("busan_rock_festival")
    ].iloc[0]
    assert rock["route_numbers"] == "123|33"
    assert bool(rock["historical_profile_available"]) is True
    assert (
        rock["historical_profile_match_basis"]
        == "selected_historical_venue_profile"
    )
    assert (
        rock["historical_profile_source_date"]
        == collect_bus_stops.BUS_PROFILE_SOURCE_DATE
    )
    assert snapshot["distance_m"].between(0, 1000).all()
    assert snapshot["source_url"].eq(
        collect_bus_stops.BUS_STOP_SOURCE_URL
    ).all()
    assert snapshot["source_date"].eq(
        collect_bus_stops.BUS_STOP_SOURCE_DATE
    ).all()


def test_loader_returns_normalized_place_frame(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "stops.csv"
    row = {
        column: ""
        for column in collect_bus_stops.SNAPSHOT_COLUMNS
    }
    row.update(
        {
            "festival_id": "busan_rock_festival",
            "festival_name": "부산국제록페스티벌",
            "festival_center_map_x": 128.9732,
            "festival_center_map_y": 35.1691,
            "place_name": "삼락생태공원",
            "category": "버스정류장",
            "distance_m": 215.4,
            "map_x": 128.974,
            "map_y": 35.17,
            "transport_type": "bus_stop",
            "stop_id": "500000001",
            "ars_no": "15001",
            "stop_type": "일반",
            "route_numbers": "123|33",
            "historical_profile_available": True,
            "historical_profile_source_date": "2023-07-31",
            "source": collect_bus_stops.BUS_STOP_SOURCE,
            "source_url": collect_bus_stops.BUS_STOP_SOURCE_URL,
            "source_date": collect_bus_stops.BUS_STOP_SOURCE_DATE,
            "source_record_number": 1,
            "source_package_sha256": "abc",
        }
    )
    with snapshot_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=collect_bus_stops.SNAPSHOT_COLUMNS,
        )
        writer.writeheader()
        writer.writerow(row)

    result = collect_bus_stops.load_bus_stops_for_festival(
        "busan_rock_festival",
        snapshot_path,
    )

    assert result.columns.tolist() == collect_bus_stops.LOADER_COLUMNS
    assert result.iloc[0].to_dict() == {
        "place_name": "삼락생태공원",
        "category": "버스정류장",
        "distance_m": 215.4,
        "map_x": 128.974,
        "map_y": 35.17,
        "transport_type": "bus_stop",
        "stop_id": "500000001",
        "ars_no": "15001",
        "stop_type": "일반",
        "source": collect_bus_stops.BUS_STOP_SOURCE,
        "route_numbers": "123|33",
        "historical_profile_available": True,
    }


def test_loader_rejects_historical_profile_for_current_dadaepo(
    tmp_path: Path,
) -> None:
    snapshot_path = tmp_path / "stops.csv"
    row = {
        column: ""
        for column in collect_bus_stops.SNAPSHOT_COLUMNS
    }
    row.update(
        {
            "festival_id": "busan_sea_festival",
            "festival_name": "부산바다축제",
            "festival_center_map_x": 128.9680,
            "festival_center_map_y": 35.0464,
            "place_name": "다대포해수욕장",
            "category": "버스정류장",
            "distance_m": 100,
            "map_x": 128.9681,
            "map_y": 35.0465,
            "transport_type": "bus_stop",
            "stop_id": "500000001",
            "ars_no": "10001",
            "stop_type": "일반",
            "route_numbers": "1003",
            "historical_profile_available": True,
            "historical_profile_match_basis": (
                "selected_historical_venue_profile"
            ),
            "historical_profile_source_date": "2023-07-31",
            "source": collect_bus_stops.BUS_STOP_SOURCE,
            "source_url": collect_bus_stops.BUS_STOP_SOURCE_URL,
            "source_date": collect_bus_stops.BUS_STOP_SOURCE_DATE,
            "source_record_number": 1,
            "source_package_sha256": "abc",
        }
    )
    pd.DataFrame(
        [row],
        columns=collect_bus_stops.SNAPSHOT_COLUMNS,
    ).to_csv(snapshot_path, index=False, encoding="utf-8-sig")

    with pytest.raises(ValueError, match="Haeundae"):
        collect_bus_stops.load_bus_stops_for_festival(
            "busan_sea_festival",
            snapshot_path,
        )


def test_repository_snapshot_has_three_festivals_within_one_km() -> None:
    snapshot_path = collect_bus_stops.DEFAULT_OUTPUT_PATH
    assert snapshot_path.exists()
    snapshot = pd.read_csv(snapshot_path, encoding="utf-8-sig")
    assert set(snapshot["festival_id"]) == {
        "busan_sea_festival",
        "busan_rock_festival",
        "busan_film_festival",
    }
    assert snapshot["distance_m"].between(0, 1000).all()
    assert snapshot["source_url"].eq(
        collect_bus_stops.BUS_STOP_SOURCE_URL
    ).all()
    assert snapshot["source_date"].astype(str).eq("2025-01-21").all()
    sea = snapshot[
        snapshot["festival_id"].eq("busan_sea_festival")
    ]
    matched_sea = sea[sea["historical_profile_available"].astype(bool)]
    assert not matched_sea.empty
    assert matched_sea["historical_profile_match_basis"].eq(
        "full_city_raw_exact_local_stop_name"
    ).all()


def test_full_city_profile_supports_local_dadaepo_and_lookup(
    tmp_path: Path,
) -> None:
    shp_path = tmp_path / "tl_bus_station_info.shp"
    _write_point_shapefile(
        shp_path,
        [
            {
                "arsno": "10001",
                "bstopid": "500000001",
                "bstopnm": "다대포 테스트",
                "gpsx": 128.9681,
                "gpsy": 35.0465,
                "stoptype": "일반",
            },
            {
                "arsno": "20001",
                "bstopid": "500000002",
                "bstopnm": "삼락 테스트",
                "gpsx": 128.9733,
                "gpsy": 35.1692,
                "stoptype": "일반",
            },
            {
                "arsno": "30001",
                "bstopid": "500000003",
                "bstopnm": "센텀 테스트",
                "gpsx": 129.1273,
                "gpsy": 35.1713,
                "stoptype": "일반",
            },
        ],
    )
    festival_master = tmp_path / "festival_master.csv"
    selected_bus = tmp_path / "bus_source_selected.csv"
    boarding_source = tmp_path / "busan_bus_boarding_20230731.csv"
    _write_festival_master(festival_master)
    _write_selected_bus(selected_bus)
    _write_full_boarding_source(boarding_source)
    snapshot = collect_bus_stops.build_bus_stop_snapshot(
        shp_path,
        festival_master_path=festival_master,
        selected_bus_path=selected_bus,
    )

    profiles = collect_bus_stops.build_historical_bus_profiles(
        snapshot,
        boarding_source,
    )

    assert len(profiles) == 72
    sea_profile = profiles[
        profiles["festival_id"].eq("busan_sea_festival")
        & profiles["stop_id"].eq("500000001")
        & profiles["hour"].eq(18)
    ].iloc[0]
    assert sea_profile["historical_bus_activity_count"] == 25
    assert sea_profile["historical_bus_profile_score"] == 100
    assert sea_profile["route_numbers"] == "11|96"
    assert sea_profile["matched_raw_rows"] == 2
    assert sea_profile["matched_raw_stop_code_count"] == 2
    assert bool(sea_profile["name_aggregated"]) is True
    assert sea_profile["source"] == "bus_boarding_profile_20230731"
    assert sea_profile["measurement_type"] == "proxy"
    assert sea_profile["confidence"] == "low"

    enriched = collect_bus_stops.apply_full_profile_availability(
        snapshot,
        profiles,
    )
    sea_stop = enriched[
        enriched["festival_id"].eq("busan_sea_festival")
    ].iloc[0]
    assert bool(sea_stop["historical_profile_available"]) is True
    assert sea_stop["historical_profile_match_basis"] == (
        "full_city_raw_exact_local_stop_name"
    )
    assert sea_stop["route_numbers"] == "11|96"

    profile_path = tmp_path / "profiles.csv"
    collect_bus_stops.write_historical_bus_profiles(
        profiles,
        profile_path,
    )
    lookup = collect_bus_stops.lookup_bus_stop_hourly_profile(
        "busan_sea_festival",
        "500000001",
        18,
        profile_path=profile_path,
    )
    assert lookup == {
        "stop_id": "500000001",
        "hour": 18,
        "historical_bus_profile_score": 100.0,
        "source": "bus_boarding_profile_20230731",
        "measurement_type": "proxy",
        "confidence": "low",
        "name_aggregated": True,
    }
    assert (
        collect_bus_stops.lookup_bus_stop_hourly_profile(
            "busan_sea_festival",
            "unmatched",
            18,
            profile_path=profile_path,
        )
        is None
    )

    attached = collect_bus_stops.attach_bus_stop_hourly_profiles(
        pd.DataFrame(
            [
                {"stop_id": "500000001"},
                {"stop_id": "unmatched"},
            ]
        ),
        "busan_sea_festival",
        18,
        profile_path=profile_path,
    )
    assert attached.iloc[0]["historical_bus_profile_score"] == 100
    assert pd.isna(
        attached.iloc[1]["historical_bus_profile_score"]
    )

    prediction_rows = pd.DataFrame(
        [
            {
                "place_name": "버스 일치",
                "transport_type": "bus_stop",
                "stop_id": "500000001",
                "hour": 18,
            },
            {
                "place_name": "버스 미일치",
                "transport_type": "bus_stop",
                "stop_id": "unmatched",
                "hour": 18,
            },
            {
                "place_name": "비버스",
                "transport_type": "subway_station",
                "stop_id": "500000001",
                "hour": 18,
            },
            {
                "place_name": "다른 시간",
                "transport_type": "bus_stop",
                "stop_id": "500000001",
                "hour": 17,
            },
        ],
        index=[10, 5, 5, 20],
    )
    prediction_result = (
        collect_bus_stops.attach_bus_stop_profiles_to_prediction_rows(
            prediction_rows,
            "busan_sea_festival",
            profile_path=profile_path,
        )
    )
    assert len(prediction_result) == len(prediction_rows)
    assert prediction_result.index.tolist() == [10, 5, 5, 20]
    assert prediction_result["place_name"].tolist() == [
        "버스 일치",
        "버스 미일치",
        "비버스",
        "다른 시간",
    ]
    assert prediction_result.iloc[0][
        "historical_bus_profile_score"
    ] == 100
    assert prediction_result.iloc[0][
        "historical_bus_profile_source"
    ] == "bus_boarding_profile_20230731"
    assert prediction_result.iloc[0][
        "historical_bus_profile_measurement_type"
    ] == "proxy"
    assert prediction_result.iloc[0][
        "historical_bus_profile_confidence"
    ] == "low"
    assert bool(
        prediction_result.iloc[0][
            "historical_bus_profile_name_aggregated"
        ]
    )
    assert pd.isna(
        prediction_result.iloc[1]["historical_bus_profile_score"]
    )
    assert pd.isna(
        prediction_result.iloc[2]["historical_bus_profile_score"]
    )
    assert prediction_result.iloc[3][
        "historical_bus_profile_score"
    ] == 0
