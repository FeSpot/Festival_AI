# 실행 가이드

## 1. VS Code에서 폴더 열기

압축을 푼 뒤 VS Code에서 `festival-congestion-ai` 폴더를 엽니다.

## 2. 가상환경 만들기

```powershell
python -m venv .venv
```

## 3. 가상환경 실행

```powershell
.venv\Scripts\activate
```

실행 정책 오류가 나오면 PowerShell에서 아래 명령어를 한 번 실행합니다.

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 4. 라이브러리 설치

```powershell
pip install -r requirements.txt
```

## 5. 환경변수 파일 만들기

```powershell
copy .env.example .env
```

`.env` 파일을 열고 `TOUR_API_KEY`와 `PUBLIC_DATA_SERVICE_KEY`에
공공데이터포털 서비스키를 넣습니다. 각각 TourAPI와 기상청 단기예보 조회에
사용됩니다.

음식점·카페·편의점·주차장도 조회하려면 카카오 개발자 사이트에서
발급한 REST API 키를 다음처럼 입력합니다.

```env
KAKAO_REST_API_KEY=발급받은_REST_API_키
```

부산시설공단 공영주차장 실시간 API를 활용신청했다면 승인된 키를 별도로
입력합니다. 입력하지 않으면 통합주차포털 공개 조회를 best-effort
fallback으로 사용합니다.

```env
PARKING_SERVICE_KEY=활용신청한_공공데이터_키
PARKING_LIVE_CACHE_MINUTES=5
PARKING_STALE_MINUTES=10
PARKING_PORTAL_FALLBACK_ENABLED=true
```

## 6. 한국관광공사 TourAPI에서 축제 일정 가져오기

TourAPI의 축제 날짜는 `eventstartdate`, `eventenddate`이며 `YYYYMMDD` 형식입니다.
수집 코드는 이 값을 저장하면서 내부 예측용 `start_date`, `end_date`, `days`도 함께 계산합니다.
축제 기간은 3일로 고정하지 않고 시작일~종료일 전체 기간을 사용합니다.

최근 변경 내용은 다음 흐름입니다.

- 축제 일정 수집: `data/raw/festival_master.csv`
- 축제별 주변 1km 장소 수집: `data/raw/nearby_places/{festival_id}_nearby_1km.csv`
- 예측 실행: `src/predict.py`가 축제 정보와 해당 축제의 주변 장소 CSV를 함께 읽어 예측합니다.

저장소의 기본 `festival_master.csv`에는 공식 발표된 2026년 세 축제 일정과
대표 개최지 좌표가 들어 있습니다.

부산 축제를 예시로 수집하려면 아래처럼 실행합니다. 부산 지역 코드는 `6`입니다.
검색 결과 중 모델이 지원하는 부산바다축제, 부산국제록페스티벌,
부산국제영화제만 `festival_master.csv`에 저장됩니다.

```powershell
python src/collect_tourapi.py --mode festivals --event-start-date 20260801 --event-end-date 20261231 --area-code 6
```

축제 좌표 기준 주변 1km 장소를 수집하려면 아래처럼 실행합니다.

```powershell
python src/collect_tourapi.py --mode nearby
```

## 7. 모델 학습

현재 모델은 부산바다축제, 부산국제록페스티벌, 부산국제영화제의 3개 축제를
대상으로 학습합니다.

먼저 원천 자료를 결합해 학습 데이터를 생성합니다.

```powershell
python src/build_historical_training_data.py
```

이어서 모델을 학습합니다.

```powershell
python -m src.train_model
```

성공하면 `models/congestion_model.joblib` 파일이 생성됩니다.

## 8. 예측 테스트

```powershell
python src/predict.py
```

## 9. API 서버 실행

```powershell
uvicorn src.api:app --reload
```

브라우저에서 아래 주소를 열면 됩니다.

```text
http://127.0.0.1:8000/docs
```

예측 요청은 `docs/example_request.json`처럼 `eventstartdate`, `eventenddate`를 넣어 보낼 수 있습니다.

축제 ID만 보내 일정·좌표·주변 장소·날씨를 자동으로 결합하려면
`POST /predict/auto`를 사용합니다.

```powershell
$body = '{"festival_id":"busan_sea_festival"}'
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict/auto `
  -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body $body
```

특정 날짜와 시간대의 축제장 및 주변 1km 혼잡도만 필요하면
`POST /predict/time`을 사용합니다.

```powershell
$body = @'
{
  "festival_id": "busan_sea_festival",
  "date": "2026-08-07",
  "time": "19:00",
  "force_refresh": false
}
'@

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict/time `
  -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body $body
```

정상 응답:

```json
{
  "festival_id": "busan_sea_festival",
  "festival_name": "부산바다축제",
  "date": "2026-08-07",
  "time": "19:00",
  "time_range": "19:00~20:00",
  "festival_congestion": {
    "score": 66.7,
    "level": "혼잡"
  },
  "nearby_1km_summary": {
    "metric_name": "예상 상대 혼잡지수",
    "expected_relative_congestion_index": 54.3,
    "radius_m": 1000,
    "place_count": 59,
    "scored_place_count": 54,
    "unscored_place_count": 5,
    "average_score": 54.3,
    "level": "보통",
    "status": "available",
    "confidence": "low",
    "confidence_basis": "minimum_confidence_of_eligible_independent_signals",
    "minimum_required_signal_count": 2,
    "minimum_required_signal_confidence": "low",
    "meets_minimum_signal_requirement": true,
    "meets_minimum_confidence_requirement": true,
    "aggregation_method": "equal_weighted_independent_signals",
    "composite_signal_count": 2,
    "signal_coverage": {
      "available_signal_count": 2,
      "possible_signal_count": 3,
      "coverage_ratio": 0.667
    },
    "signals": [
      {
        "signal_id": "food_cafe_area_activity",
        "average_score": 48.2,
        "level": "보통"
      },
      {
        "signal_id": "transport_access",
        "average_score": 60.4,
        "level": "보통"
      }
    ]
  },
  "nearby_1km_congestion": [
    {
      "place_name": "다대포 원조해물칼국수",
      "category": "음식",
      "distance_m": 103.1,
      "score": 66.3,
      "level": "혼잡",
      "longitude": 128.9683988,
      "latitude": 35.0472971,
      "distance_source": "coordinate_recalculated",
      "distance_verified": true
    }
  ],
  "nearby_1km_category_congestion": {
    "restaurants": {
      "category": "음식점",
      "place_count": 15,
      "average_score": 66.3,
      "level": "혼잡",
      "places": []
    },
    "cafes": {
      "category": "카페",
      "place_count": 15,
      "average_score": 64.5,
      "level": "혼잡",
      "places": []
    },
    "parking_lots": {
      "category": "주차장",
      "place_count": 15,
      "average_score": 63.8,
      "level": "혼잡",
      "score_semantics": "access_congestion_proxy",
      "score_breakdown": {
        "observed_occupancy": {
          "metric_name": "주차 실측 점유율",
          "average_score": null
        },
        "access_congestion_proxy": {
          "metric_name": "주차장 접근 혼잡 대체값",
          "average_score": 63.8
        }
      },
      "places": []
    }
  },
  "data_metadata": {}
}
```

`time`은 `HH:00` 형식의 정각만 허용합니다. 요청 날짜나 시간이 축제 예측
범위를 벗어나면 `400`, 요청 형식이 잘못되면 `422`를 반환합니다.
응답은 해당 시간대 하나만 포함하며 별도의 장소명 입력은 받지 않습니다.

축제 이름과 날짜만 보내 추천 도착 시간과 하루 전체 혼잡도를 조회하려면
`POST /predict/date`를 사용합니다.

```powershell
$body = @'
{
  "festival_name": "부산바다축제",
  "date": "2026-08-07",
  "force_refresh": false
}
'@

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict/date `
  -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body $body
```

응답 구조:

```json
{
  "festival_id": "busan_sea_festival",
  "festival_name": "부산바다축제",
  "date": "2026-08-07",
  "recommended_arrival": {
    "time": "16:00",
    "time_range": "16:00~17:00",
    "main_event_time": "19:00",
    "expected_congestion": {
      "score": 57.1,
      "level": "보통"
    },
    "reason": "주요 행사 1~3시간 전 시간대 중 예상 혼잡도가 가장 낮습니다."
  },
  "hourly_congestion": [
    {
      "time": "08:00~09:00",
      "festival_congestion": {
        "score": 42.5,
        "level": "보통"
      }
    }
  ],
  "data_metadata": {}
}
```

`hourly_congestion`에는 해당 날짜의 운영 시간 전체가 시간 순서대로
반환되며 각 항목에는 축제장 혼잡도만 포함됩니다. 주변 1km 혼잡도는
`POST /predict/time`에서 조회합니다. 지원하지 않는 축제 이름이나 날짜
형식은 `422`, 축제 기간 밖 날짜는 `400`을 반환합니다.

자동 예측은 최신 캐시가 없을 때 TourAPI와 기상청 단기예보 API를 조회합니다.
외부 API 갱신에 실패하면 이전 캐시, 저장소의 기본 CSV 순서로 대체합니다.
캐시는 `data/cache/`에 저장되며 3시간 동안 재사용됩니다. 최신 캐시가 있어도
다시 조회하려면 요청 본문에 `"force_refresh": true`를 추가합니다.

응답의 `data_metadata`에는 축제 정보, 주변 장소, 날씨, 예상 방문객 수의
출처와 캐시·추정 여부가 표시됩니다. TourAPI는 예상 방문객 수를 제공하지
않으므로 현재 예상 방문객 수는 항상 `is_estimated: true`로 표시됩니다.

응답의 `arrival_recommendations`에는 축제 일차별 추천 도착 시간이 포함됩니다.
주요 행사 1~3시간 전 범위에서 예상 혼잡도가 가장 낮은 시간을 선택하며,
해당 범위가 없으면 주요 행사 이전의 이용 가능한 시간 중에서 선택합니다.

각 시간대의 `nearby_1km_category_congestion`에는 반경 1km 음식점·카페·
주차장의 장소 수, 평균 혼잡도와 수집된 전체 장소가 포함됩니다.
카테고리에 해당하는 장소가 없으면 점수는 `null`, 등급은 `정보 없음`입니다.

`nearby_1km_summary.expected_relative_congestion_index`가 정식
`예상 상대 혼잡지수`입니다. 음식·카페 상권 활동, 접근 혼잡 대체값, 주차
실측 점유율 중 신뢰도 `low` 이상인 독립 신호가 최소 2개일 때만 같은 비중으로
계산합니다. 기준 미달이면 canonical 필드와 호환 alias `average_score`가 모두
`null`이며 `status`에 이유가 표시됩니다. 신호별 근거는 `signal_coverage`,
`signals`, `components`에서 확인합니다. 학습 근거가 없는 장소는 목록에
유지되지만 점수는 `null`이며 이 계산에서 제외됩니다.

주차장 카테고리는 실측 점유율과 접근 혼잡 대체값을 서로 평균하지 않습니다.
`score_breakdown.observed_occupancy`와
`score_breakdown.access_congestion_proxy`에서 별도로 확인하며, 장소별 항목도
각각 `observed_occupancy` 또는 `access_congestion_proxy` 객체를 반환합니다.

카카오 REST API 키가 설정돼 있으면 축제 개최지를 기준으로 음식점·카페·
편의점·주차장을 페이지·분할 검색한 뒤 장소 ID 중복을 제거하고, WGS84
좌표로 거리를 다시 계산해 1km 이내 결과만 TourAPI 장소와 합칩니다.
장소의 위도와 경도는 혼잡도 응답에 포함되어 카카오 지도 마커로 사용할
수 있습니다. 좌표가 있는 장소는 서버가 거리를 다시 계산하며
`distance_verified=true`로 반환합니다. 좌표가 없는 저장 장소는 제공된
거리를 사용하고 `distance_verified=false`로 구분합니다.

신선한 공영주차장 점유 데이터가 있고 관측 시각과 요청 시간대가 같으면
해당 주차장 점수는 모델 추정값 대신 실제 점유율을 사용합니다. 응답의
`measurement_type`, `source`, `observed_at`, `available_spaces`,
`capacity`에서 적용 여부를 확인할 수 있습니다.

API는 다음 범위만 허용합니다.

- 축제: 부산바다축제, 부산국제록페스티벌, 부산국제영화제
- 축제 기간: 최대 14일
- 수동 `POST /predict` 주변 장소: 안전 상한 1,000개, 축제장에서 1km 이내
- 자동 수집 주변 장소: 개수 상한 없음, 축제장에서 1km 이내
- 시간별 날씨: 축제 기간과 운영 시간 안에서 최대 336개
- 중복 날짜 형식: 서로 같은 날짜일 때만 허용
- 메인 행사 시간: 축제 운영 시간 안에서만 허용
- 좌표: 경도 -180~180, 위도 -90~90

## 10. 추가로 필요한 데이터 개선

- 실제 방문자/혼잡도 기준 데이터 수집
- 규칙 기반 혼잡도 점수를 실제 데이터 기반으로 개선
