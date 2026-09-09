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

FESTIVAL_LOCATIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "busan_sea_festival": {
        "메인무대": (
            "무대",
            "메인무대",
            "메인 무대",
            "메인 스테이지",
            "메인스테이지",
            "매인무대",
            "매인 무대",
            "매인 스테이지",
            "본무대",
            "본 무대",
            "주무대",
            "주 무대",
            "공연장",
            "공연 장소",
            "공연하는 곳",
            "공연 무대",
            "행사 무대",
            "행사장 무대",
            "스테이지",
            "메인 stage",
            "main stage",
            "mainstage",
        ),
        "푸드트럭존": (
            "푸드트럭존",
            "푸드트럭 존",
            "푸드 트럭 존",
            "푸드트럭",
            "푸드 트럭",
            "푸드존",
            "푸드 존",
            "먹거리존",
            "먹거리 존",
            "먹거리 부스",
            "음식 부스",
            "음식 파는 곳",
            "밥 파는 곳",
            "간식 파는 곳",
            "먹는 곳",
            "식사 공간",
            "food truck",
            "food zone",
        ),
        "입구": (
            "입구",
            "정문",
            "정문 입구",
            "메인 입구",
            "메인 게이트",
            "출입구",
            "들어가는 곳",
            "입장하는 곳",
            "입장 장소",
            "입장 줄",
            "티켓 확인하는 곳",
            "게이트",
            "main gate",
            "entrance",
        ),
        "화장실": (
            "화장실",
            "화장실 근처",
            "남자 화장실",
            "여자 화장실",
            "남성 화장실",
            "여성 화장실",
            "공중화장실",
            "공중 화장실",
            "임시 화장실",
            "화장실 앞",
            "화장실 쪽",
            "화장실 가는 길",
            "볼일 보는 곳",
            "toilet",
            "restroom",
            "bathroom",
            "wc",
        ),
        "주차장": (
            "주차장",
            "주차 구역",
            "주차 공간",
            "주차하는 곳",
            "차 세우는 곳",
            "주차장 입구",
            "주차장 출구",
            "공영주차장",
            "임시 주차장",
            "parking",
            "parking lot",
        ),
        "안내소": (
            "안내소",
            "종합안내소",
            "종합 안내소",
            "안내 부스",
            "안내 데스크",
            "도움 받는 곳",
            "문의하는 곳",
            "인포메이션",
            "information",
            "information desk",
        ),
        "셔틀버스 탑승장": (
            "셔틀버스 탑승장",
            "셔틀 버스 탑승장",
            "셔틀버스 정류장",
            "셔틀 정류장",
            "셔틀 타는 곳",
            "버스 타는 곳",
            "버스 정류장",
            "셔틀 승강장",
            "shuttle bus",
            "shuttle stop",
        ),
    }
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


def normalize_festival_location(
    festival_id: str,
    raw_location: str,
) -> tuple[str | None, float, str]:
    """축제별 별칭을 이용해 사용자가 입력한 장소를 대표 장소명으로 통일한다."""

    locations = FESTIVAL_LOCATIONS.get(festival_id)
    if locations is None:
        return None, 0.0, "unsupported_festival"

    compact = _compact(raw_location)
    if not compact:
        return None, 0.0, "empty"

    aliases = {
        _compact(alias): canonical
        for canonical, location_aliases in locations.items()
        for alias in (canonical, *location_aliases)
    }
    if compact in aliases:
        return aliases[compact], 1.0, "festival_alias"

    contained = [
        (alias, canonical)
        for alias, canonical in aliases.items()
        if len(alias) >= 2 and alias in compact
    ]
    if contained:
        _, canonical = max(contained, key=lambda item: len(item[0]))
        return canonical, 0.97, "contained_alias"

    best_alias = ""
    best_canonical: str | None = None
    best_score = 0.0
    for alias, canonical in aliases.items():
        score = SequenceMatcher(None, compact, alias).ratio()
        if score > best_score:
            best_alias = alias
            best_canonical = canonical
            best_score = score

    threshold = 0.72 if len(compact) >= 4 else 0.8
    if best_canonical is not None and best_score >= threshold:
        return best_canonical, round(best_score, 6), f"fuzzy:{best_alias}"
    return None, round(best_score, 6), "unmatched"
