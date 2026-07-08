"""공통 설정 파일"""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "congestion_model.joblib"

load_dotenv(BASE_DIR / ".env")

TOUR_API_KEY = os.getenv("TOUR_API_KEY", "")
PUBLIC_DATA_SERVICE_KEY = (
    os.getenv("PUBLIC_DATA_SERVICE_KEY", "")
    or os.getenv("WEATHER_SERVICE_KEY", "")
    or TOUR_API_KEY
)
MOBILE_APP = os.getenv("MOBILE_APP", "FestivalCongestionAI")
MOBILE_OS = os.getenv("MOBILE_OS", "ETC")

# 혼잡도 등급 기준 (커밋 테스트)
CONGESTION_LEVELS = [
    (0, 30, "여유"),
    (31, 60, "보통"),
    (61, 80, "혼잡"),
    (81, 100, "매우 혼잡"),
]
