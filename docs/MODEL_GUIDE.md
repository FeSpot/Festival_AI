# 데이터 학습 및 모델 사용 가이드

이 문서는 Festival Congestion AI가 **어떤 데이터로 혼잡도를 만들고**, **어떻게 모델을 학습·평가하며**, **학습된 모델을 어떻게 사용하는지** 설명합니다.

## 1. 한눈에 보는 전체 흐름

```text
도시철도·버스·도로 이동량 + 날씨·일정 ─> Extra Trees ─> 축제장·교통
행정동 시간대별 카드·방문인구 ─────────> 축제·지역·시간 프로필 ─> 음식·카페
신선한 공영주차장 실시간 점유율 ────────────────────────────────> 주차
실시간 값 없음: 교통 모델 ─────────> 주변 접근 혼잡 추정 ───────> 주차
                                      │
                         2025년 홀드아웃 평가
                                      v
                           Python 함수 또는 FastAPI
```

현재 저장소의 학습 데이터는 부산의 3개 축제, 2022~2025년 자료로 구성됩니다.

- 부산바다축제
- 부산국제록페스티벌
- 부산국제영화제
- 총 4,864행: 2022년 1,744행, 2023년 1,264행, 2024년 928행, 2025년 928행
- 축제장 1,136행, 교통 3,584행, 음식·카페 공통 지역 지표 144행
- 이동량 행은 축제일마다, 지역 활동량 행은 해당 월의 대표일에
  08:00~24:00를 한 시간 단위로 구성

## 2. 사용한 데이터

| 구분 | 역할 | 위치 또는 출처 |
|---|---|---|
| 도시철도 승하차 | 축제장과 인근 역의 시간대별 혼잡 패턴 | `data/raw/transit_ridership/`, 공공데이터포털 부산교통공사 자료 |
| 버스 승하차 | 축제장 단위 보조 이동량 | `data/raw/mobility/bus.csv` |
| 도로 교통량 | 축제장 단위 보조 이동량 | `data/raw/mobility/road.csv` |
| 시간대별 날씨 | 기온, 강수량, 강수 여부 | `data/raw/weather_asos/`, 기상청 ASOS 부산 지점(159) |
| 공식 관람객 수 | 원천 이력과 응답 메타데이터 보존(현재 모델 특성에서는 제외) | `data/raw/visitor_counts/festival_attendance.csv` |
| 행정동 시간대별 카드 이용 | 음식·카페 주변 지역의 시간대별 수요 대리지표 | [부산광역시 일별 행정동 시간 소비매출 월별 일평균](https://www.data.go.kr/data/15147852/fileData.do) |
| 행정동 시간대별 방문인구 | 음식·카페 주변 지역의 시간대별 체류 수요 대리지표 | [부산광역시 일별 행정동 시간 생활인구 월별 일평균](https://www.data.go.kr/data/15142761/fileData.do) |
| 행정동 업종별 카드 이용 | `음식/주점` 업종 수요의 출처·규모 확인 | [부산광역시 일별 행정동 업종 소비매출 월별 일평균](https://www.data.go.kr/data/15147853/fileData.do) |
| 축제 일정·인근 지점 | 축제 기간, 주요 시간, 역과의 거리 | `src/build_historical_training_data.py`의 설정 |

버스와 도로 자료는 실제 공개 관측값이지만, 원 관측일의 시간대 패턴을 알려진 축제일에 옮긴 **대리 지표(proxy)**입니다. `data/raw/mobility/source_metadata.csv`에는 `source_observation_date`, `is_transferred_proxy`, `is_festival_day_observation`, `applies_to_mobility_profiles`가 들어 있어 축제 당일 실측인지, 다른 날짜 패턴을 옮긴 값인지 확인할 수 있습니다.

부산바다축제는 연도별 공식 장소가 달라서 기간별 주변 역을 다르게 적용합니다. 2022년은 다대포·해운대·광안리, 2023년은 해운대·다대포, 2024~2025년은 다대포 기준입니다. 현재 버스·도로 보조 지표는 검증된 해운대권 매핑이 있는 2022~2023년 바다축제에만 적용하고, 다대포 단독 연도는 도시철도와 날씨 중심으로 학습합니다. 현재 장소 예측에는 전역 Extra Trees와 가장 최근 동일 장소 연도의 시간대 프로필을 50:50으로 결합합니다. 2025년 평가에는 2024년 다대포 자료만 프로필로 사용해 홀드아웃 누수를 막았습니다.

공개된 실제 관람객 수가 없는 연도를 임의의 실측값으로 채우지는 않습니다.
현재 공식 관람객 수가 저장된 것은 부산국제영화제 2022~2025년입니다.
축제가 끝난 뒤 집계되는 관람객 수가 사전 예측에 섞이는 것을 막기 위해
`expected_total_visitors`와 `source_visitor_count`는 현재 모델 특성에서
제외하고 출처 확인용으로만 보존합니다.

음식·카페 자료는 개별 매장의 좌석 점유율이 아닙니다. 공식 XLSX에서 확인되는
2023~2025년의 축제 개최 행정동별 월·시간 카드 이용 건수와 방문인구를 결합한
`area_activity_proxy`입니다. 월평균 값을 주변 매장 수만큼 복제하지 않고,
축제·월·시간마다 음식·카페 공통 행을 하나만 생성합니다. 따라서 음식·카페 평가 점수는
지역 수요 패턴을 얼마나 잘 맞히는지를 뜻하며, 특정 매장의 빈자리 정확도를
뜻하지 않습니다. 공개 업종 분류가 `음식/주점`까지여서 음식과 카페는 같은
지역 수요 원천을 사용하며, 이 자료만으로 두 업종의 실제 점유 차이는
구분할 수 없습니다.

공개된 과거 주차장 점유 이력은 확인되지 않아 주차 학습행은 만들지 않았습니다.
`python -m src.collect_parking_history`를 주기적으로 실행하면 신선한 실시간
점유 스냅샷을 `data/raw/parking_history/parking_occupancy_snapshots.csv`에
중복 없이 쌓을 수 있습니다. 신선한 실시간 관측이 있으면 그 값을 사용합니다.
실시간 값이 없으면 교통 모델로 주차장까지의 접근 혼잡도를 추정합니다. 이는
주차 면수나 만차율이 아니므로 `measurement_type=proxy`,
`source=transport_access_proxy`, `confidence=low`로 구분합니다.

## 3. 학습용 정답값을 만드는 방법

모델의 정답 열은 `congestion_score`입니다. 실제 관람객 수를 직접 정답으로 사용하지 않고, 이용 가능한 이동량을 다음 절차로 0~100 점수로 변환합니다.

1. 축제와 대상 유형(`festival` 또는 `nearby`)별로 각 이동량의 최댓값을 구합니다.
2. 각 시간의 이동량을 해당 최댓값으로 나눠 0~1로 정규화합니다.
3. 아래 가중 평균을 계산합니다.

| 이동량 | 기본 가중치 |
|---|---:|
| 도시철도 | 40% |
| 버스 | 25% |
| 도로 | 15% |
| 유동인구 | 20% |

4. 특정 행에 없는 데이터 채널은 0으로 간주하지 않고 제외하며, 남은 가중치의 합이 1이 되도록 자동 재조정합니다.
5. 최종 점수는 `20 + 정규화값 × 80`으로 계산하고 0~100 범위로 제한합니다. 사용 가능한 이동량이 전혀 없으면 0점입니다.

따라서 이 모델의 출력은 **프로젝트 내부 기준의 예상 상대 혼잡지수**입니다. “예상 방문객 35,000명”처럼 절대 인원으로 해석하면 안 됩니다.

음식·카페 지역 지표는 위 이동량 점수와 별도로 계산합니다. 카드 이용 건수와
방문인구를 결합하고, 2023~2024년 전체 축제 지역의 5백분위와 95백분위를
고정 기준으로 사용해 20~100점으로 변환합니다. 해마다 자기 최댓값을
100점으로 만드는 방식이 아니므로 연도 간 크기를 비교할 수 있습니다.

혼잡 단계는 예측 점수를 다음처럼 표시합니다.

| 점수 | 단계 |
|---:|---|
| 0~30 | 여유 |
| 30 초과~60 | 보통 |
| 60 초과~80 | 혼잡 |
| 80 초과~100 | 매우 혼잡 |

## 4. 모델에 들어가는 특성

숫자형 특성은 표준화(`StandardScaler`)하고, 범주형 특성은 원-핫 인코딩(`OneHotEncoder`)합니다. 학습 때 보지 못한 범주는 오류 없이 무시하도록 설정되어 있습니다.

### 숫자형 14개

- 일정/시간: `festival_day`, `hour`, `day_of_week`, `is_weekend`
- 시간 구간: `is_lunch_time`, `is_dinner_time`, `is_night_time`, `is_opening_time`, `is_closing_time`, `is_main_event_time`
- 날씨: `temperature`, `rain_mm`, `is_rain`
- 주변 정보: `distance_m`

행정동 지역 지표는 Extra Trees에 넣지 않고 별도의 시간 프로필로 사용합니다.
축제일·요일·날씨·개별 장소 거리처럼 원자료에 없는 값도 비워 두어 임의의
특성이 학습에 섞이지 않게 했습니다. 과거 학습자료가 역 1~6개인 반면 실제 API는 수백 개 장소를
반환할 수 있어 분포가 크게 다른 `nearby_place_count`와
`nearby_avg_distance_m`은 모델 특성에서 제외했습니다.

### 범주형 3개

- `festival_name`: 축제명
- `target_type`: 축제장(`festival`) 또는 주변 장소(`nearby`)
- `place_category`: 축제장 또는 교통 장소 유형. 음식·카페는 공통 지역 프로필에서 처리

## 5. 학습과 평가 방법

알고리즘은 `ExtraTreesRegressor`입니다.

| 설정 | 값 |
|---|---:|
| 트리 수 | 250 |
| 최대 깊이 | 12 |
| 리프의 최소 샘플 수 | 2 |
| 특성 선택 비율 | 80% |
| 난수 시드 | 42 |

무작위로 행을 섞어 나누지 않고 시간 순서를 고려한 **최신 연도 홀드아웃** 방식을 사용합니다.

- 학습: 2022~2024년, 3,936행
- 평가: 2025년, 928행
- 평가지표: MAE(평균 절대 오차), R²(결정계수)
- Extra Trees는 이동량 정답 4,720행만 사용하고, 음식·카페 144행은 별도의 축제·지역·시간 프로필로 저장
- 평가가 끝난 뒤 Extra Trees와 음식·카페 프로필 모두 2022~2025년의 사용 가능한 전체 자료로 다시 생성
- 교통 자료의 많은 행이 축제장 행을 압도하지 않도록 Extra Trees의 카테고리별 총 학습 가중치를 동일하게 적용

현재 최신 연도 홀드아웃 결과는 다음과 같습니다.

| 평가 대상 | 2025 평가행 | MAE | R² | 정답의 성격 |
|---|---:|---:|---:|---|
| 전체 | 928 | 2.87 | 0.927 | 두 예측 구성요소와 바다축제 보완 결과를 합친 값 |
| 축제장 | 256 | 2.88 | 0.901 | 이동량 대리지표, Extra Trees 및 설정된 동일 장소 프로필 |
| 교통 | 624 | 2.93 | 0.893 | 역 승하차 대리지표, Extra Trees 및 설정된 동일 장소 프로필 |
| 음식·카페 | 48 | 2.01 | 0.986 | 행정동 지역 활동량, 시간 프로필 |
| 주차 | 0 | 평가 불가 | 평가 불가 | 공개 과거 점유 정답 없음 |

음식·카페의 높은 R²를 개별 매장 혼잡 정확도로 해석하면 안 됩니다. 동일한
공식 지역 지표의 연도 간 시간대 패턴 평가입니다. 시간만 사용하는
단순 기준선은 MAE 19.28, R² 0.199였고, 지역까지 구분한 프로필은 그보다
지역 활동 패턴을 더 잘 재현했습니다. 결과는 모델 파일의
`evaluation.by_place_category`에도 행 수와 정답 유형을 함께 저장합니다.

축제별 결과와 부산바다축제 보완 전후는 다음과 같습니다. 부산국제록페스티벌과
부산국제영화제에는 보완 프로필을 적용하지 않아 전후 수치가 같습니다.

| 축제 | 2025 평가행 | 보완 전 MAE / R² | 보완 후 MAE / R² |
|---|---:|---:|---:|
| 부산바다축제 | 112 | 8.94 / 0.075 | 6.72 / 0.348 |
| 부산국제록페스티벌 | 160 | 2.71 / 0.968 | 2.71 / 0.968 |
| 부산국제영화제 | 656 | 2.25 / 0.964 | 2.25 / 0.964 |

바다축제 이동량 96행만 보면 전역 Extra Trees는 MAE 10.20, R² 0.022였고,
2024년 다대포 시간 프로필과 50:50으로 결합한 결과는 MAE 7.61,
R² 0.312였습니다. 평가 JSON의 `evaluation.by_festival`,
`evaluation.unblended_production_baseline.by_festival`,
`evaluation.festival_model_supplements`에 이 값과 프로필 장소·연도·가중치를
함께 저장합니다.

## 6. 처음부터 다시 학습하기

프로젝트 루트에서 PowerShell을 사용합니다.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

외부 데이터를 새로 내려받아 전처리하려면 `.env`에 공공데이터포털 서비스 키를 입력한 뒤 실행합니다. 이미 저장된 원본 캐시만 사용할 때는 키 없이도 실행할 수 있습니다.

```powershell
# 원천 자료를 결합해 학습 CSV 생성
python src/build_historical_training_data.py

# 모델 학습, 최신 연도 평가, 전체 데이터 재학습 및 저장
python -m src.train_model
```

생성되는 주요 파일은 다음과 같습니다.

- `data/processed/historical_training_data.csv`: 최종 학습 데이터
- `data/processed/historical_training_metadata.csv`: 축제·연도별 원천 파일과 매칭 결과
- `data/processed/historical_weather_data.csv`: 정규화한 날씨 데이터
- `data/processed/model_evaluation.json`: 최신 연도 홀드아웃의 전체·카테고리별 평가 결과
- `models/congestion_model.joblib`: 전처리기와 모델을 묶은 최종 파일

학습 데이터가 이미 준비되어 있다면 `python -m src.train_model`만 실행하면 됩니다.

## 7. 학습된 모델 사용하기

### 방법 A: 가장 간단한 예측 확인

```powershell
python src/predict.py
```

`data/raw/festival_master.csv`의 첫 축제와 해당 축제의 `data/raw/nearby_places/{festival_id}_nearby_1km.csv`를 읽어 예측 JSON 일부를 출력합니다.

### 방법 B: FastAPI로 사용

서버를 실행합니다.

```powershell
uvicorn src.api:app --reload
```

브라우저에서 `http://127.0.0.1:8000/docs`를 열면 요청을 직접 시험할 수 있습니다. PowerShell에서는 다음처럼 호출합니다.

```powershell
$body = Get-Content -Raw -Encoding utf8 docs/example_request.json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict `
  -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body $body
```

요청 본문 예시는 `docs/example_request.json`에 있습니다. 날짜는 TourAPI 형식인 `YYYYMMDD` 또는 `YYYY-MM-DD`를 사용할 수 있습니다.

축제 ID만으로 외부 데이터를 자동 결합할 수도 있습니다.

```powershell
$body = '{"festival_id":"busan_sea_festival"}'
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict/auto `
  -Method Post `
  -ContentType 'application/json; charset=utf-8' `
  -Body $body
```

`/predict/auto`는 다음 순서로 입력을 구성합니다.

1. TourAPI에서 지원 축제의 일정·좌표와 주변 1km 장소를 조회합니다.
2. 카카오 REST API 키가 있으면 음식점·카페·편의점·주차장을 검색하고 좌표상 1km 이내 결과를 합칩니다.
3. 기상청 단기예보가 축제 기간을 포함하면 시간별 기온·강수량을 적용합니다.
4. 조회가 실패하면 이전 캐시를, 캐시도 없으면 `data/raw`의 기본값을 사용합니다.
5. 응답의 `data_metadata`에 각 값의 출처와 캐시·추정 여부를 표시합니다.
6. 주요 행사 1~3시간 전 중 혼잡도가 가장 낮은 시간을 일차별 추천 도착 시간으로 제공합니다.

외부 데이터 캐시는 `data/cache/`에 3시간 동안 유지됩니다. TourAPI에는 예상
방문객 수 항목이 없으므로 `expected_total_visitors`는 기준 파일의 추정값이며
`data_metadata.expected_total_visitors.is_estimated`가 `true`로 반환됩니다.
이 값은 화면 안내와 메타데이터용이며 현재 혼잡도 모델 입력에는 사용하지 않습니다.

필수 입력은 다음과 같습니다.

- 축제 식별 정보: 아래에서 서로 일치하는 `festival_id`, `festival_name`
  - `busan_sea_festival` / `부산바다축제`
  - `busan_rock_festival` / `부산국제록페스티벌`
  - `busan_film_festival` / `부산국제영화제`
- 기간: `eventstartdate`와 `eventenddate`, 또는 `start_date`와 `end_date`, 또는 시작일과 `days`
- 위치: `map_x`(경도), `map_y`(위도)
- 주변 장소 목록: 장소명, 유형, 축제장과의 거리(m)

수동 `POST /predict` 입력은 축제 기간 최대 14일, 주변 장소 안전 상한
1,000개로 제한됩니다. 자동 수집 엔드포인트에는 장소 개수 상한을 적용하지
않습니다.
주변 장소 거리는 0~1,000m여야 하며 시간별 날씨는 축제 기간과 운영 시간
안에 있어야 합니다. 날짜를 두 형식으로 함께 보낼 때는 값이 일치해야 하며,
`days`도 시작일과 종료일로 계산한 기간과 같아야 합니다. `main_event_hour`는
운영 시간 안에 있어야 하고, 경도와 위도는 각각 -180~180, -90~90 범위여야
합니다.

`main_event_hour`, `temperature`, `rain_mm`은 가급적 실제 값을 넣어야 합니다.
생략하면 코드의 기본값이 사용되어 예측 신뢰도가 떨어질 수 있습니다.
`expected_total_visitors`는 호환성과 화면 표시를 위해 받을 수 있지만 현재
혼잡도 점수에는 영향을 주지 않습니다. 날짜·시간별 예보가 있으면
`weather_by_hour`에 넣을 수 있고, 해당 시간 슬롯의 `temperature`,
`rain_mm`, `is_rain`이 예보값으로 대체됩니다.

```json
"weather_by_hour": [
  {"date": "2025-08-01", "hour": 19, "temperature": 27.5, "rain_mm": 0},
  {"timestamp": "2025-08-01T20:00:00", "temperature": 26.8, "rain_mm": 1.2}
]
```

### 방법 C: Python 코드에서 사용

```python
import pandas as pd

from src.predict import predict_festival_and_nearby

festival = {
    "festival_id": "busan_sea_festival",
    "festival_name": "부산바다축제",
    "eventstartdate": "20250801",
    "eventenddate": "20250803",
    "start_hour": 8,
    "end_hour": 24,
    "map_x": 128.9666,
    "map_y": 35.0475,
    "expected_total_visitors": 80000,
    "main_event_hour": 19,
    "temperature": 29,
    "rain_mm": 0,
    "weather_by_hour": [
        {"date": "2025-08-01", "hour": 19, "temperature": 27.5, "rain_mm": 0}
    ],
}

nearby_places = pd.DataFrame([
    {
        "place_name": "다대포해수욕장역 주변",
        "category": "교통",
        "distance_m": 300,
        "map_x": 128.965,
        "map_y": 35.048,
    },
    {
        "place_name": "축제장 입구 상권",
        "category": "음식점",
        "distance_m": 180,
        "map_x": 128.967,
        "map_y": 35.047,
    },
])

result = predict_festival_and_nearby(festival, nearby_places)
print(result)
```

기본 반환값에는 축제 위치, 날짜·시간별 축제장 점수와 최대 20개의 주변 장소
점수가 포함됩니다. 좌표가 있는 주변 장소에는 `longitude`와 `latitude`가
포함되어 카카오 지도 마커에 사용할 수 있습니다. 모델의 원시 예측값은 최종
단계에서 0~100으로 제한하고 소수점 첫째 자리로 반올림합니다.

추천 도착 시간은 다음 구조로 반환됩니다.

```json
{
  "arrival_recommendations": [
    {
      "date": "2026-08-07",
      "day": "1일차",
      "recommended_arrival_time": "17:00",
      "recommended_arrival_window": "17:00~18:00",
      "main_event_time": "19:00",
      "expected_congestion": {
        "score": 42.3,
        "level": "보통"
      },
      "reason": "주요 행사 1~3시간 전 시간대 중 예상 혼잡도가 가장 낮습니다."
    }
  ]
}
```

`nearby_1km_summary`의 정식 지표는 `예상 상대 혼잡지수`이며 canonical 필드는
`expected_relative_congestion_index`입니다. 음식·카페 상권 활동, 접근 혼잡
대체값, 주차 실측 점유율을 독립 신호로 묶고 같은 비중으로 평균합니다. 단,
신뢰도 `low` 이상인 독립 신호가 최소 2개여야 지수를 공개합니다. 기준 미달이면
지수와 호환 alias `average_score`는 `null`이고, `status`가
`insufficient_signals` 또는 `insufficient_confidence`가 됩니다.
`minimum_required_signal_count`, `minimum_required_signal_confidence`,
`confidence`, `confidence_basis`에서 판정 근거를 확인할 수 있습니다. 같은 상권
점수를 가진 음식점이 많이 수집돼도 지수에서 비중이 커지지 않습니다. 실측
주차가 여러 곳이면 `sum(occupied_spaces) / sum(capacity)`로 점유 신호를
계산합니다.

시간대별 음식점·카페·주차장 혼잡도는 다음 구조로 반환됩니다. 음식점과 카페의
`average_score`는 해당 카테고리 장소의 지역 대체값 평균이며, `places`에는
혼잡도순 상위 10개 장소가 포함됩니다. 음식점과 카페는 같은 축제·시간이면
동일한 지역 상권 점수를 받습니다. 개별 매장의 실제 붐빔 차이를 뜻하지
않습니다. 주차장은 실측 점유율과 접근 혼잡 대체값을 절대 평균하지 않으며,
`score_breakdown.observed_occupancy`와
`score_breakdown.access_congestion_proxy`로 나눠 반환합니다. 호환
`average_score`는 실측이 있으면 실측값, 없으면 접근 대체값을 가리키고
`score_semantics`가 그 의미를 명시합니다.

```json
{
  "nearby_1km_category_congestion": {
    "restaurants": {
      "category": "음식점",
      "place_count": 12,
      "average_score": 40.1,
      "level": "보통",
      "places": [
        {
          "place_name": "주변 음식점",
          "category": "음식",
          "distance_m": 180.0,
          "score": 40.1,
          "level": "보통",
          "longitude": 128.967,
          "latitude": 35.047
        }
      ]
    },
    "cafes": {
      "category": "카페",
      "place_count": 8,
      "average_score": 40.1,
      "level": "보통",
      "places": []
    },
    "parking_lots": {
      "category": "주차장",
      "place_count": 5,
      "average_score": 78.3,
      "level": "혼잡",
      "places": []
    }
  }
}
```

## 8. 모델 파일에 저장된 내용 확인

`congestion_model.joblib`은 단순 모델뿐 아니라 전처리 파이프라인과 특성 목록, 평가 분할 정보도 함께 저장합니다.

```python
import joblib

bundle = joblib.load("models/congestion_model.joblib")

print(bundle.keys())
# pipeline, numeric_features, categorical_features, evaluation,
# festival_recent_hour_profiles

print(bundle["evaluation"])
```

주의: `joblib` 파일은 Python 객체를 복원하므로 출처를 신뢰할 수 있는 모델 파일만 불러와야 합니다.

## 9. 해석 시 주의사항

- 정답값이 실측 혼잡도 또는 실제 입장객 수가 아니라 여러 이동량으로 만든 상대 지수입니다.
- 학습 범위가 부산 3개 축제와 2022~2025년에 한정되어, 새로운 지역·축제 유형에 대한 일반화 성능은 보장되지 않습니다.
- 음식·카페 학습 근거는 행정동 단위 지역 활동량이며 개별 매장 자료가 아닙니다. 같은 카테고리·시간의 장소별 결과는 실제 좌석 점유 차이를 구분하지 못합니다.
- 음식점·카페의 장소별 결과는 공개 실시간 점유 데이터가 없는 모델 추정값이며 응답에서 `measurement_type=predicted`, `confidence=low`로 구분합니다.
- 공영주차장은 신선한 부산시설공단 점유 데이터가 있고 관측 날짜·시간대가 예측 행과 같을 때 실시간 점유율로 교체합니다. 없으면 교통 기반 접근 혼잡 추정값을 쓰며, 이를 실제 만차율로 해석하면 안 됩니다.
- 버스정류장 점수는 2023-07-31 노선별 승하차 자료를 정류장명으로 합산한 시간대별 상대 proxy입니다. 실시간 혼잡이 아니며 현재 좌표 스냅샷과 이름이 연결되지 않은 정류장은 `정보 없음`으로 반환합니다.
- 편의점·관광 등 학습 정답이 없는 장소는 점수를 만들지 않고 `source=unsupported_place_category`, `confidence=none`으로 반환합니다.
- `POST /predict/time`은 기본 20개·카테고리별 10개 표시 제한과 수동 입력의 1,000개 상한을 적용하지 않아 해당 시간대에 수집된 1km 장소를 모두 반환합니다.
- 일부 버스·도로 자료는 축제 당일 관측이 아니라 다른 관측일의 시간대 패턴을 옮긴 값입니다.
- 수동 `/predict`에 날짜·시간별 날씨를 넣지 않으면 하나의 `temperature`, `rain_mm` 기본값이 전체 기간에 반복됩니다. `/predict/auto`도 축제일이 단기예보 범위 밖이거나 API 조회에 실패하면 같은 기본값을 사용하고 이를 응답 메타데이터에 표시합니다.
- 최신 연도 홀드아웃은 시간 누수를 줄이지만, 결과는 현재 지원하는 부산 3개 축제에만 적용됩니다.

코드 기준 상세 위치는 다음과 같습니다.

- 데이터 생성과 점수 계산: `src/build_historical_training_data.py`
- 특성 생성: `src/features.py`
- 학습과 평가: `src/train_model.py`
- 모델 로딩과 예측: `src/predict.py`
- 외부 API 자동 보강과 캐시: `src/live_data.py`
- 카카오 Local API 검색과 거리 계산: `src/collect_kakao.py`
- 부산 공영주차장 실시간 점유율: `src/parking_live.py`
- HTTP API: `src/api.py`
