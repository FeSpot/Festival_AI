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
    ),
    "서브무대 앞": (
        "서브무대 앞",
        "서브 무대 앞",
        "서브무대",
        "서브 무대",
        "서브 스테이지",
        "sub stage",
    ),
    "정문 입구": ("정문 입구", "정문", "메인 게이트", "main gate"),
    "푸드트럭존": ("푸드트럭존", "푸드 트럭 존", "푸드존", "먹거리 부스"),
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

    # '메인무댜 앞' 같은 한 글자 오타는 통과시키되, 애매한 장소는 기타로 둔다.
    threshold = 0.72 if len(compact) >= 4 else 0.8
    if best_score >= threshold:
        return best_canonical, round(best_score, 6), f"fuzzy:{best_alias}"
    return "기타", round(best_score, 6), "unmatched"
