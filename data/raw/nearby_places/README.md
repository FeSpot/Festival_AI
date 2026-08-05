# 카카오 주변 장소 오프라인 스냅샷

`{festival_id}_nearby_1km.csv`는 카카오 Local API의 카테고리 검색 결과를
축제 대표 좌표 기준 직선거리 1 km로 다시 검증한 런타임 fallback입니다.
음식점(`FD6`), 카페(`CE7`), 편의점(`CS2`), 주차장(`PK6`), 지하철역
(`SW8`)을 포함하며 장소 ID, WGS84 좌표, 주소, 카카오맵 URL과 출처를
보존합니다.

카카오 API는 한 검색 영역에서 `pageable_count`를 최대 45개까지만
노출합니다. 수집기는 모든 페이지의 `total_count`, `pageable_count`,
`is_end`를 검증하고 노출 한도에 걸린 원을 더 작은 원으로 나눕니다.
모든 최종 원의 페이지가 끝났을 때만 결과를 반환하며, 최대 분할 깊이에서도
한도가 해소되지 않거나 응답·페이지가 불완전하면 오류를 내고 기존 CSV를
하나도 교체하지 않습니다.

- API 문서: https://developers.kakao.com/docs/ko/local/dev-guide#search-by-category
- 생성 명령: `python -m src.collect_kakao`
- 기본 입력: `data/raw/festival_master.csv`
- 기본 반경: 1,000 m
- 저장 방식: 세 축제를 먼저 메모리에서 완전 수집한 뒤 CSV를 원자적으로 교체

각 CSV 옆의 `{festival_id}_nearby_1km.metadata.json`에는 수집 시각,
API 요청 수, 카테고리별 페이지·공간 분할 통계, 반경 밖 제거 수, 중복 제거
수, 최종 행 수와 CSV SHA-256이 들어 있습니다. `complete=true`, 모든
카테고리의 `complete=true`, `terminal_incomplete_area_count=0`인
스냅샷만 런타임 fallback으로 사용합니다.

2026-08-03 수집 스냅샷의 최종 행 수는 다음과 같습니다. 최신 수치와 해시는
항상 각 metadata JSON을 기준으로 확인합니다.

| 축제 | 장소 수 |
|---|---:|
| 부산바다축제 | 252 |
| 부산국제록페스티벌 | 450 |
| 부산국제영화제 | 833 |

실시간 Kakao 캐시는 `schema_version=2`와 완전성 metadata를 함께
저장합니다. 이전 형식처럼 metadata가 없는 부분 수집 캐시는 재사용하지
않습니다.
