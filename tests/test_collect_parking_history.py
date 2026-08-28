import csv
from datetime import datetime, timedelta

from src import collect_parking_history
from src import parking_live


NOW = datetime(2026, 7, 30, 13, 35, tzinfo=parking_live.KST)


def _fresh_record(
    parking_id="P001",
    updated_at="2026-07-30T13:30:00+09:00",
    **overrides,
):
    record = {
        "parking_id": parking_id,
        "parking_name": "센텀 공영주차장",
        "parking_count": 72,
        "available_count": 28,
        "max_count": 100,
        "occupancy_score": 72.0,
        "congestion_level": "혼잡",
        "updated_at": updated_at,
        "age_seconds": 300,
        "freshness": "fresh",
        "is_fresh": True,
        "source": parking_live.OFFICIAL_SOURCE,
        "source_url": parking_live.OFFICIAL_DATASET_URL,
    }
    record.update(overrides)
    return record


def _read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_append_preserves_provenance_counts_score_and_coordinates(tmp_path):
    output = tmp_path / "snapshots.csv"
    portal_record = _fresh_record(
        parking_id="12",
        parking_name="해운대 센텀시티",
        parking_count=62,
        available_count=21,
        max_count=83,
        occupancy_score=74.7,
        source=parking_live.PUBLIC_PORTAL_SOURCE,
        source_url=parking_live.PUBLIC_PORTAL_URL,
        source_note=parking_live.PUBLIC_PORTAL_NOTE,
        latitude=35.1768939,
        longitude=129.1266353,
        address="부산광역시 해운대구 센텀중앙로 55",
    )

    summary = collect_parking_history.append_fresh_snapshots(
        [portal_record],
        output_path=output,
        collected_at=NOW,
    )

    assert summary.appended == 1
    row = _read_rows(output)[0]
    assert row["parking_id"] == "12"
    assert row["updated_at"] == "2026-07-30T13:30:00+09:00"
    assert row["collected_at"] == "2026-07-30T13:35:00+09:00"
    assert row["measurement_type"] == "live_parking_observation"
    assert row["reliability"] == "medium"
    assert row["source"] == parking_live.PUBLIC_PORTAL_SOURCE
    assert row["source_url"] == parking_live.PUBLIC_PORTAL_URL
    assert row["source_note"] == parking_live.PUBLIC_PORTAL_NOTE
    assert row["parking_count"] == "62"
    assert row["available_count"] == "21"
    assert row["max_count"] == "83"
    assert row["occupancy_score"] == "74.7"
    assert row["latitude"] == "35.1768939"
    assert row["longitude"] == "129.1266353"
    assert row["address"] == "부산광역시 해운대구 센텀중앙로 55"


def test_append_rejects_stale_unknown_and_invalid_records(tmp_path):
    output = tmp_path / "snapshots.csv"
    stale = _fresh_record(
        parking_id="stale",
        freshness="stale",
        is_fresh=False,
    )
    unknown = _fresh_record(
        parking_id="unknown",
        updated_at=None,
        age_seconds=None,
        freshness="unknown",
        is_fresh=False,
    )
    invalid_score = _fresh_record(
        parking_id="bad-score",
        occupancy_score=20.0,
    )
    inconsistent_counts = _fresh_record(
        parking_id="bad-counts",
        available_count=20,
    )
    missing_timezone = _fresh_record(
        parking_id="no-zone",
        updated_at="2026-07-30T13:30:00",
    )

    summary = collect_parking_history.append_fresh_snapshots(
        [stale, unknown, invalid_score, inconsistent_counts, missing_timezone],
        output_path=output,
        collected_at=NOW,
    )

    assert summary.received == 5
    assert summary.appended == 0
    assert summary.skipped_stale == 2
    assert summary.skipped_invalid == 3
    assert summary.skipped_duplicate == 0
    assert not output.exists()


def test_append_deduplicates_existing_and_same_batch_by_id_and_updated_at(
    tmp_path,
):
    output = tmp_path / "snapshots.csv"
    first = _fresh_record()
    initial = collect_parking_history.append_fresh_snapshots(
        [first],
        output_path=output,
        collected_at=NOW,
    )
    second_time = _fresh_record(
        updated_at="2026-07-30T13:31:00+09:00",
        age_seconds=240,
    )

    repeated = collect_parking_history.append_fresh_snapshots(
        [first, second_time, second_time],
        output_path=output,
        collected_at=NOW,
    )

    assert initial.appended == 1
    assert repeated.appended == 1
    assert repeated.skipped_duplicate == 2
    rows = _read_rows(output)
    assert len(rows) == 2
    assert [row["updated_at"] for row in rows] == [
        "2026-07-30T13:30:00+09:00",
        "2026-07-30T13:31:00+09:00",
    ]


def test_collect_uses_best_effort_contract_without_network(tmp_path):
    captured = {}

    def fake_fetcher(service_key, **kwargs):
        captured["service_key"] = service_key
        captured.update(kwargs)
        return [_fresh_record()]

    summary = collect_parking_history.collect_parking_history(
        service_key="test-key",
        output_path=tmp_path / "snapshots.csv",
        timeout=3,
        fresh_for=timedelta(minutes=7),
        now=NOW,
        fetcher=fake_fetcher,
    )

    assert summary.appended == 1
    assert captured == {
        "service_key": "test-key",
        "timeout": 3,
        "now": NOW,
        "fresh_for": timedelta(minutes=7),
        "strict": True,
    }
