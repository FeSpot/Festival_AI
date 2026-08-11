"""축제 관람객에게 개방된 주차장만 엄격하게 허용합니다.

카카오 PK6에는 아파트·학교·매장 전용 주차장이 함께 포함됩니다. 장소명에
``공영``이 들어가는지만으로는 실제 관람객 이용 가능 여부를 보장할 수
없으므로, 공식 운영 근거를 확인한 주차장을 축제별 허용 목록으로 관리합니다.
목록에 없는 주차장은 안전하게 제외(fail closed)합니다.
"""

from __future__ import annotations

import re
from typing import Mapping

import pandas as pd

try:
    from .config import PARKING_CATEGORY_ALIASES
except ImportError:
    from config import PARKING_CATEGORY_ALIASES


VISITOR_PARKING_INVENTORY: dict[str, tuple[dict[str, object], ...]] = {
    "busan_sea_festival": (
        {
            "canonical_name": "다대포해변공원 몰운대 공영주차장",
            "place_ids": ("248048731",),
            "aliases": ("다대포해변공원 몰운대 공영주차장",),
            "source_url": (
                "https://www.saha.go.kr/portal/contents.do?mId=0403030000"
            ),
        },
        {
            "canonical_name": "낙조분수대 주차장",
            "place_ids": ("1407114273",),
            "aliases": ("낙조분수대 주차장",),
            "source_url": (
                "https://www.saha.go.kr/portal/contents.do?mId=0403030000"
            ),
        },
        {
            "canonical_name": "중앙 공영주차장",
            "place_ids": ("1607319405",),
            "aliases": ("중앙 공영주차장",),
            "source_url": (
                "https://www.saha.go.kr/portal/contents.do?mId=0403030000"
            ),
        },
    ),
    "busan_rock_festival": (
        {
            "canonical_name": "삼락천로 공영주차장",
            "place_ids": ("21827874",),
            "aliases": ("삼락천로 공영주차장",),
            "source_url": (
                "https://www.bisco.or.kr/news/news08/news08_1/04/"
                "?CategoryGubun=&MODE=V&P=55&PC=20&PrivateKey="
                "&TempDel=&bIdx=26077&bcIdx=13&nowTabIndex="
                "&searchId=&searchKeyword="
            ),
        },
    ),
    "busan_film_festival": (
        {
            "canonical_name": "영화의전당 주차장",
            "place_ids": ("583186507",),
            "aliases": ("영화의전당 주차장",),
            "source_url": (
                "https://www.biff.kr/kor/html/schedule/theater.asp"
                "?s_idx=95&s_theater=BT"
            ),
        },
        {
            "canonical_name": "신세계 센텀시티 복합주차장",
            "place_ids": ("1343082610",),
            "aliases": ("부산센텀시티몰 주차장",),
            "source_url": (
                "https://myboon.shinsegae.com/store/main.do?storeCd=SC00008"
            ),
        },
        {
            "canonical_name": "APEC나루공원 주차장",
            "place_ids": ("27575166",),
            "aliases": ("APEC나루공원 주차장",),
            "source_url": (
                "https://www.haeundae.go.kr/board/view.do?boardId="
                "BBS_0000076&dataSid=3136025&menuCd="
                "DOM_000000102005001001&paging=ok&startPage=1"
            ),
        },
        {
            "canonical_name": "롯데백화점 부산센텀점 일반주차장",
            "place_ids": ("817945260",),
            "aliases": ("롯데백화점 부산센텀점 주차장",),
            "source_url": (
                "https://www.lotteshopping.com/store/main?cstrCd=0027"
            ),
        },
        {
            "canonical_name": "해운대센텀시티 공영주차장",
            "place_ids": ("1616660267",),
            "aliases": (
                "해운대센텀시티 공영주차장",
                "해운대 센텀시티",
            ),
            "source_url": (
                "https://www.bisco.or.kr/custom/custom10/custom10_02/01/"
                "custom_01_view.asp?branch=00017&page=11&vocno=25000479"
            ),
        },
        {
            "canonical_name": "BEXCO 제1전시장 일반주차장",
            "place_ids": ("17932890",),
            "aliases": ("벡스코 주차장6",),
            "source_url": (
                "https://www.bexco.co.kr/kor/CMS/Contents/Contents.do"
                "?mCode=MN091"
            ),
        },
        {
            "canonical_name": "BEXCO 제2전시장 일반주차장",
            "place_ids": ("26342006",),
            "aliases": ("벡스코 제2전시장 지하주차장",),
            "source_url": (
                "https://www.bexco.co.kr/kor/CMS/Contents/Contents.do"
                "?mCode=MN091"
            ),
        },
    ),
}


def _is_parking_category(value: object) -> bool:
    normalized = str(value or "").strip().lower()
    return any(alias in normalized for alias in PARKING_CATEGORY_ALIASES)


def _normalized_name(value: object) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", str(value or "").strip().lower())


def _kakao_place_id(value: object) -> str | None:
    match = re.search(r"place\.map\.kakao\.com/(\d+)", str(value or ""))
    return match.group(1) if match else None


def _matching_rule(
    festival_id: str,
    place: Mapping[str, object],
) -> dict[str, object] | None:
    place_id = _kakao_place_id(place.get("place_url"))
    normalized_name = _normalized_name(place.get("place_name"))
    for rule in VISITOR_PARKING_INVENTORY.get(festival_id, ()):
        if place_id and place_id in rule["place_ids"]:
            return rule
        aliases = {
            _normalized_name(alias)
            for alias in rule["aliases"]
        }
        if normalized_name and normalized_name in aliases:
            return rule
    return None


def apply_verified_visitor_parking_access(
    nearby: pd.DataFrame,
    festival_id: str,
) -> pd.DataFrame:
    """관람객 이용이 검증된 축제별 주차장만 추천 가능으로 표시합니다."""

    result = nearby.copy()
    for field in (
        "recommendation_eligible",
        "recommendation_eligibility_source",
        "recommendation_eligibility_basis",
        "festival_visitor_access_verified",
        "visitor_access_verification_source_url",
        "canonical_parking_name",
    ):
        if field not in result:
            result[field] = pd.NA

    for index, place in result.iterrows():
        if not _is_parking_category(place.get("category")):
            continue
        rule = _matching_rule(festival_id, place)
        is_verified = rule is not None
        result.at[index, "recommendation_eligible"] = is_verified
        result.at[index, "festival_visitor_access_verified"] = is_verified
        result.at[
            index,
            "recommendation_eligibility_source",
        ] = "festival_visitor_parking_inventory"
        result.at[
            index,
            "recommendation_eligibility_basis",
        ] = (
            "general_visitor_access_verified"
            if is_verified
            else "not_in_verified_festival_visitor_parking_inventory"
        )
        if rule is not None:
            result.at[index, "place_name"] = rule["canonical_name"]
            result.at[index, "visitor_access_verification_source_url"] = rule[
                "source_url"
            ]
            result.at[index, "canonical_parking_name"] = rule[
                "canonical_name"
            ]
    return result
