from __future__ import annotations

import re
from difflib import SequenceMatcher


CANONICAL_LOCATIONS: dict[str, tuple[str, ...]] = {
    "메인무대 앞": (
        "메인무대 앞",
        "메인 무대 앞",
        "메인무대",
        "메인 무대",
        "메인 스테이지",
        "메인스테이지",
        "main stage",
        "mainstage",
        "본무대",
        "주무대",
    ),
    "서브무대 앞": (
        "서브무대 앞",
        "서브 무대 앞",
        "서브무대",
        "서브 무대",
        "서브 스테이지",
        "sub stage",
    ),
    "정문 입구": ("정문 입구", "정문", "입구", "메인 게이트", "main gate"),
    "푸드트럭존": (
        "푸드트럭존",
        "푸드 트럭 존",
        "푸드트럭",
        "푸드 트럭",
        "푸드존",
        "먹거리 부스",
    ),
    "주차장 입구": ("주차장 입구", "주차장", "주차 구역", "parking"),
    "화장실": ("화장실", "남자 화장실", "여자 화장실", "toilet", "restroom"),
    "안내소": ("안내소", "종합 안내소", "인포메이션", "information"),
    "셔틀버스 탑승장": (
        "셔틀버스 탑승장",
        "셔틀 버스 탑승장",
        "셔틀버스 정류장",
        "셔틀 정류장",
    ),
}


def _compact(value: str) -> str:
    value = value.casefold().strip()
    value = re.sub(r"[^0-9a-z가-힣]", "", value)
    return value


ALIASES = {
    _compact(alias): canonical
    for canonical, aliases in CANONICAL_LOCATIONS.items()
    for alias in aliases
}

REPRESENTATIVE_LOCATION_NAMES = {
    "메인무대 앞": "메인 무대",
    "서브무대 앞": "서브 무대",
    "정문 입구": "입구",
    "푸드트럭존": "푸드트럭존",
    "주차장 입구": "주차장",
    "화장실": "화장실",
    "안내소": "안내소",
    "셔틀버스 탑승장": "셔틀버스 탑승장",
}


def normalize_location(raw_location: str) -> tuple[str, float, str]:
    """Return canonical location, confidence, and matching method."""
    compact = _compact(raw_location)
    if not compact:
        return "기타", 0.0, "empty"

    if compact in ALIASES:
        return ALIASES[compact], 1.0, "alias"

    # 장소명이 문장 속에 포함된 경우도 처리한다.
    contained = [
        (alias, canonical)
        for alias, canonical in ALIASES.items()
        if len(alias) >= 3 and alias in compact
    ]
    if contained:
        alias, canonical = max(contained, key=lambda item: len(item[0]))
        return canonical, 0.97, "contained_alias"

    best_alias = ""
    best_canonical = "기타"
    best_score = 0.0
    for alias, canonical in ALIASES.items():
        score = SequenceMatcher(None, compact, alias).ratio()
        if score > best_score:
            best_alias = alias
            best_canonical = canonical
            best_score = score

    threshold = 0.72 if len(compact) >= 4 else 0.8
    if best_score >= threshold:
        return best_canonical, round(best_score, 6), f"fuzzy:{best_alias}"
    return "기타", round(best_score, 6), "unmatched"


def extract_representative_location(text: str) -> str | None:
    """제보 설명글에 명시된 장소를 대표 장소명으로 반환한다."""

    compact = _compact(text)
    if not compact:
        return None

    contained = [
        (alias, canonical)
        for alias, canonical in ALIASES.items()
        if alias in compact
    ]
    if contained:
        _, canonical = max(contained, key=lambda item: len(item[0]))
        return REPRESENTATIVE_LOCATION_NAMES[canonical]

    best_canonical: str | None = None
    best_score = 0.0
    for alias, canonical in ALIASES.items():
        if len(alias) < 4:
            continue

        for window_length in range(len(alias) - 1, len(alias) + 2):
            for start in range(max(0, len(compact) - window_length + 1)):
                window = compact[start : start + window_length]
                score = SequenceMatcher(None, window, alias).ratio()
                if score > best_score:
                    best_canonical = canonical
                    best_score = score

    if best_canonical is not None and best_score >= 0.8:
        return REPRESENTATIVE_LOCATION_NAMES[best_canonical]
    return None
