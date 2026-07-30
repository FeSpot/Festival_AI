"""공통 설정 파일"""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "congestion_model.joblib"

SUPPORTED_FESTIVALS = {
    "busan_sea_festival": "부산바다축제",
    "busan_rock_festival": "부산국제록페스티벌",
    "busan_film_festival": "부산국제영화제",
}

MAX_FESTIVAL_DAYS = 14
MAX_NEARBY_PLACES = 1000
MAX_WEATHER_ITEMS = MAX_FESTIVAL_DAYS * 24
MAX_NEARBY_DISTANCE_M = 1000
LIVE_DATA_CACHE_HOURS = 3


def validate_supported_festival(festival_id: str, festival_name: str) -> None:
    expected_name = SUPPORTED_FESTIVALS.get(festival_id)
    if expected_name is None:
        supported_ids = ", ".join(SUPPORTED_FESTIVALS)
        raise ValueError(
            f"지원하지 않는 festival_id입니다: {festival_id}. "
            f"지원 ID: {supported_ids}"
        )
    if festival_name != expected_name:
        raise ValueError(
            f"festival_id와 festival_name이 일치하지 않습니다: "
            f"{festival_id}의 이름은 '{expected_name}'이어야 합니다."
        )


load_dotenv(BASE_DIR / ".env")

TOUR_API_KEY = os.getenv("TOUR_API_KEY", "")
PUBLIC_DATA_SERVICE_KEY = (
    os.getenv("PUBLIC_DATA_SERVICE_KEY", "")
    or os.getenv("WEATHER_SERVICE_KEY", "")
    or TOUR_API_KEY
)
MOBILE_APP = os.getenv("MOBILE_APP", "FestivalCongestionAI")
MOBILE_OS = os.getenv("MOBILE_OS", "ETC")
KAKAO_REST_API_KEY = os.getenv("KAKAO_REST_API_KEY", "")
PARKING_SERVICE_KEY = os.getenv("PARKING_SERVICE_KEY", "")
PARKING_LIVE_CACHE_MINUTES = max(
    1,
    int(os.getenv("PARKING_LIVE_CACHE_MINUTES", "5")),
)
PARKING_STALE_MINUTES = max(
    1,
    int(os.getenv("PARKING_STALE_MINUTES", "10")),
)
PARKING_PORTAL_FALLBACK_ENABLED = (
    os.getenv("PARKING_PORTAL_FALLBACK_ENABLED", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)

# 혼잡도 등급 기준
CONGESTION_LEVELS = [
    (0, 30, "여유"),
    (31, 60, "보통"),
    (61, 80, "혼잡"),
    (81, 100, "매우 혼잡"),
]
