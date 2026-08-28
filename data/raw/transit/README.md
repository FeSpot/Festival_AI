# 부산 버스정류소 1 km 스냅샷

`busan_bus_stops_nearby_1km_20250121.csv`는 부산광역시의
`부산광역시_버스 정류소 정보(SHP)_20250121`에서 세 축제의 현재
대표 좌표를 기준으로 직선거리 1 km 이내 정류소를 추출한 파일입니다.

- 공식 원본: https://www.data.go.kr/data/15084251/fileData.do
- 원본 기준일: 2025-01-21
- 좌표계: WGS84
- 생성 명령:

```powershell
python -m src.collect_bus_stops `
  --shapefile C:\path\to\tl_bus_station_info.shp
```

CSV에는 축제 중심 좌표, 원본 SHP 레코드 번호, 원본 패키지 SHA-256,
공식 출처 URL과 기준일이 함께 저장됩니다.

`busan_bus_stop_hourly_profiles_20230731.csv`는 부산 전역의 2023-07-31
노선·정류소별 30분 승하차 원본 17,088행과 위 위치 스냅샷의 정류장명을
정규화 후 정확히 일치시켜 만든 시간별 대리 지표입니다.

- 승하차 원본: https://www.data.go.kr/data/15123610/fileData.do
- 관측일: 2023-07-31
- 집계: 같은 정류장명의 모든 노선·방향 승하차 합계
- 점수: 각 축제권의 일치 정류장명·시간 활동량 최대값을 100으로 환산
- 성격: `measurement_type=proxy`, `confidence=low`

현재 위치 스냅샷은 총 156개 정류장입니다.

| 축제 | 1 km 정류장 | 승하차 원본 이름 일치 |
|---|---:|---:|
| 부산바다축제 | 44 | 31 |
| 부산국제록페스티벌 | 32 | 21 |
| 부산국제영화제 | 80 | 58 |

시간별 프로필은 일치한 110개 `stop_id`에 대해 24시간씩 총 2,640행이며,
`festival_id + stop_id + hour`가 유일 키입니다.

점수는 같은 축제권 안의 정류장과 시간대를 비교하는 상대 지표이며 실시간
혼잡도나 차량 내부 혼잡도가 아닙니다. 일치하지 않은 정류장에는 점수를
만들지 않습니다.

`bus_source_selected.csv`의 부산바다축제 자료는 과거 해운대 프로필이므로
현재 다대포에는 전이하지 않습니다. 다대포 프로필은 반드시 부산 전역
원본에서 현재 1 km 정류장명과 직접 일치한 값만 사용합니다.

코드에서는 다음 함수로 읽을 수 있습니다.

```python
from src.collect_bus_stops import (
    load_bus_stops_for_festival,
    lookup_bus_stop_hourly_profile,
)

stops = load_bus_stops_for_festival("busan_sea_festival")
profile = lookup_bus_stop_hourly_profile(
    "busan_sea_festival",
    stop_id="501180000",
    hour=19,
)
```

Docker 런타임 이미지는 `data/raw/transit` 디렉터리 전체를 복사합니다.
이 복사가 빠지면 API가 `FileNotFoundError`를 가용 데이터 없음으로 처리해
로컬에는 있는 정류장과 시간 프로필이 컨테이너 응답에서 누락될 수 있습니다.
이미지는 `TZ=Asia/Seoul`과 `tzdata`도 함께 설정하므로 naive local time을
사용하는 캐시 기준 시각이 호스트 실행과 동일한 KST를 따릅니다.
