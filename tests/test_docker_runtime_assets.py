from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_runtime_image_uses_kst_and_contains_bus_snapshots() -> None:
    dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")

    assert "TZ=Asia/Seoul" in dockerfile
    assert "ARG DEBIAN_FRONTEND=noninteractive" in dockerfile
    assert "install -y --no-install-recommends tzdata" in dockerfile
    assert "COPY data/raw/transit ./data/raw/transit" in dockerfile
    assert (
        "COPY models/congestion-klue-bert-edge-v2 "
        "./models/congestion-klue-bert-edge-v2"
    ) in dockerfile


def test_compose_pins_kst_even_when_env_file_is_used() -> None:
    compose = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")

    assert "environment:\n      TZ: Asia/Seoul" in compose


def test_repository_bus_assets_copied_by_runtime_are_complete() -> None:
    transit_dir = ROOT_DIR / "data" / "raw" / "transit"
    snapshot = transit_dir / "busan_bus_stops_nearby_1km_20250121.csv"
    profiles = transit_dir / "busan_bus_stop_hourly_profiles_20230731.csv"

    assert snapshot.exists() and snapshot.stat().st_size > 0
    assert profiles.exists() and profiles.stat().st_size > 0
