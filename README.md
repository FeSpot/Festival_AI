# Festival Congestion AI 기본틀

부산 축제의 **시간대별 혼잡도**와 **축제장 반경 1km 주변 혼잡도**를 예측하기 위한 AI 파트 기본 프로젝트입니다.

## 처음 보는 분을 위한 문서

- [데이터 학습 및 모델 사용 가이드](docs/MODEL_GUIDE.md): 데이터 출처, 혼잡 점수 생성법, 학습·평가 방식, 모델/API 사용법, 한계
- [실행 가이드](docs/RUN_GUIDE.md): 환경 설정부터 데이터 수집, 학습, 서버 실행까지의 순서
- [API 요청 예시](docs/example_request.json): 수동 `/predict`에 전달하는 JSON 예시

핵심 흐름은 다음과 같습니다.

```text
공공 교통·유동인구·날씨 데이터
  → 시간대별 학습 데이터와 0~100 상대 혼잡 점수 생성
  → Extra Trees 학습(2022~2024) 및 최신 연도 평가(2025)
  → 전체 연도 재학습 후 models/congestion_model.joblib 저장
  → Python 또는 FastAPI /predict로 사용
```

> 이 모델은 실제 관람객 수를 직접 예측하지 않습니다. 출력은 여러 이동량을 결합해 만든 프로젝트 내부 기준의 **예상 상대 혼잡지수**입니다. 산출 방식과 데이터 한계는 모델 가이드를 먼저 확인하세요.

## 목표 기능

- 지원 축제는 부산바다축제, 부산국제록페스티벌, 부산국제영화제 3개로 제한
- 축제 시작일~종료일 전체 기간에 대해 08:00~24:00 시간대별 혼잡도 예측
- 축제장 내부 혼잡도 예측
- 축제장 반경 1km 주변 장소별 혼잡도 예측
- 반경 1km 음식점·카페·주차장 카테고리별 혼잡도 제공
- 부산시 공식 좌표 기준 반경 1km 버스정류장과 과거 시간별 승하차 proxy 제공
- 주요 행사 전 일차별 추천 도착 시간 제공
- 결과를 백엔드/프론트에 넘길 수 있는 JSON 형태로 반환
- 한국관광공사 TourAPI의 `eventstartdate`/`eventenddate` 날짜 형식 지원

## 최근 추가된 내용

- 한국관광공사 TourAPI에서 축제 일정과 주변 장소 데이터를 수집할 수 있습니다.
- TourAPI 검색 결과 중 모델이 지원하는 3개 축제만 기준 파일에 저장합니다.
- 축제별로 주변 1km 장소 데이터를 개별 CSV로 저장해 예측 시 바로 불러올 수 있습니다.
- `/predict/auto`는 축제 ID만 받아 TourAPI 일정·주변 장소와 기상청 단기예보를 자동 결합합니다.
- 카카오 REST API 키가 있으면 음식점·카페·편의점·주차장을 페이지·분할 검색하고, 장소 ID 중복 제거와 거리 재계산 후 좌표상 1km 이내 장소만 예측 입력에 추가합니다.
- 부산시설공단 공영주차장 실시간 API를 우선 사용하고, 이용할 수 없으면 통합주차포털 공개 조회를 best-effort fallback으로 사용합니다.
- 신선한 주차 점유율은 같은 날짜·시간대의 기존 모델 점수보다 우선하며, 응답에 실측/예측 구분·출처·갱신시각·잔여면을 함께 표시합니다.
- 주변 값의 정식 명칭은 `예상 상대 혼잡지수`입니다. `expected_relative_congestion_index`는 신뢰도 `low` 이상인 독립 신호가 최소 2개일 때만 공개하고, 부족하면 `null`과 사유 `status`를 반환합니다.
- 주차 실측 점유율과 교통 기반 접근 혼잡 대체값은 별도로 집계하며 서로 평균하지 않습니다. `score_breakdown.observed_occupancy`와 `score_breakdown.access_congestion_proxy`에서 각각 확인할 수 있습니다.
- 학습 근거가 없는 편의점·관광 장소는 목록에는 남기되 점수를 `null`로 반환하고 종합 계산에서 제외합니다.
- 외부 API 실패 시 캐시와 기본값으로 대체하고 결과에 데이터 출처 및 추정 여부를 표시합니다.
- 예측 결과는 일차별 추천 도착 시간, 축제장 혼잡도, 주변 장소별 혼잡도와 음식점·카페·주차장 집계를 함께 포함하는 JSON 구조로 반환됩니다.

## 폴더 구조

```text
festival-congestion-ai/
├─ data/
│  ├─ raw/                    # 원본 데이터, 축제 기본 정보
│  └─ processed/              # 학습용 전처리 데이터
├─ models/                    # 학습된 모델 저장
├─ src/
│  ├─ config.py               # 환경변수, 공통 설정
│  ├─ collect_tourapi.py       # 한국관광공사 OpenAPI 수집 코드
│  ├─ collect_kakao.py          # 카카오 생활 편의 장소 검색과 거리 필터
│  ├─ parking_live.py           # 부산 공영주차장 실시간 점유율 수집과 정규화
│  ├─ live_data.py              # 외부 API 자동 보강, 캐시, 대체 처리
│  ├─ features.py             # 시간대/특징 데이터 생성
│  ├─ train_model.py           # 모델 학습
│  ├─ predict.py               # 예측 함수
│  └─ api.py                   # FastAPI 예측 서버
├─ docs/
│  └─ RUN_GUIDE.md             # 실행 순서
├─ requirements.txt
└─ .env.example
```

## 빠른 실행

Windows PowerShell 기준입니다.

```powershell
cd festival-congestion-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m src.train_model
python src/predict.py
uvicorn src.api:app --reload
```

## Docker로 API 실행

실제 API 키를 `.env`에 입력한 뒤 AI 서버 이미지를 빌드하고 실행합니다.
학습된 모델 파일은 Git에 저장하지 않고, 이미지 빌드 과정에서
`data/processed/historical_training_data.csv`를 사용해 생성합니다.

```powershell
copy .env.example .env
docker compose up --build -d
```

실행 확인:

```text
http://127.0.0.1:8000/docs
```

같은 Docker Compose 네트워크의 백엔드는 다음 주소로 호출할 수 있습니다.

```text
http://ai-server:8000/predict/auto
```

호스트에서 실행되는 백엔드는 다음 주소를 사용합니다.

```text
http://127.0.0.1:8000/predict/auto
```

종료:

```powershell
docker compose down
```

모델 평가는 데이터의 가장 최신 연도를 검증용으로 분리하고, 이전 연도만으로
학습한 결과를 최신 연도 홀드아웃의 `MAE`, `R2`로 출력합니다. 평가가 끝나면
실제 저장 모델은 최신 연도를 포함한 전체 데이터로 다시 학습합니다.

API 서버 실행 후 브라우저에서 아래 주소를 열면 됩니다.

```text
http://127.0.0.1:8000/docs
```

자동 예측의 요청 본문은 축제 ID 하나면 됩니다.

```json
{"festival_id": "busan_sea_festival"}
```

지원 ID는 `busan_sea_festival`, `busan_rock_festival`,
`busan_film_festival`입니다. 응답의 `data_metadata`에서 실제 API, 캐시,
기본값 중 무엇을 사용했는지 확인할 수 있습니다.

카카오 Local API를 사용하려면 카카오 개발자 사이트에서 발급한 REST API 키를
`.env`에 입력합니다. 카카오에서 받은 장소 좌표는 혼잡도 응답에 위도와
경도로 포함되어 카카오 지도 마커에 사용할 수 있습니다.

```env
KAKAO_REST_API_KEY=발급받은_REST_API_키
```

부산시설공단의 계약된 공영주차장 OpenAPI를 사용하려면 해당 서비스에
활용신청한 키를 별도로 입력합니다. 키가 없으면 공개 통합주차포털을
best-effort 방식으로 조회하며, 이 내부 조회 주소의 지속성은 보장되지
않습니다.

```env
PARKING_SERVICE_KEY=활용신청한_공공데이터_키
PARKING_LIVE_CACHE_MINUTES=5
PARKING_STALE_MINUTES=10
PARKING_PORTAL_FALLBACK_ENABLED=true
```

백엔드가 특정 날짜와 시간대의 축제장 및 주변 1km 혼잡도를 조회하려면
`POST /predict/time`을 사용합니다.

```json
{
  "date": "2026-08-07",
  "time": "19:00"
}
```

`time`은 시간 단위 모델에 맞춰 `HH:00` 형식으로 요청해야 합니다.
응답에는 해당 시간의 축제 혼잡도, 반경 1km 독립 신호 균형 혼잡도, 주변
장소별 혼잡도, 음식점·카페·주차장 카테고리별 혼잡도가 포함됩니다.
`/predict/time`은 내부 20개·카테고리별 10개 절단을 적용하지 않고,
1km 안에서 수집된 음식점·카페·주차장·대중교통 목록 전체를 반환합니다.
자동 수집 경로에는 1,000개 입력 제한도 적용하지 않습니다. 1,000개 제한은
사용자가 주변 장소 배열을 직접 보내는 `POST /predict`에만 적용됩니다.
장소 항목의 `measurement_type`이 `observed`이면 신선한 주차 점유율이고,
`predicted`이면 모델 추정값입니다. 음식점·카페는 현재 공개 실시간
점유 데이터가 없으므로 `predicted`와 낮은 신뢰도로 표시됩니다.
버스정류장은 2023-07-31 승하차 시간대 자료가 연결된 곳만 `proxy`와
낮은 신뢰도로 표시하며, 연결되지 않은 정류장은 `정보 없음`입니다.

축제 이름과 날짜만 보내 추천 도착 시간과 하루 전체 시간대별 혼잡도를
조회하려면 `POST /predict/date`를 사용합니다.

```json
{
  "festival_name": "부산바다축제",
  "date": "2026-08-07"
}
```

응답에는 해당 날짜의 `recommended_arrival`과 운영 시간 전체의
`hourly_congestion`이 포함됩니다. 이 API의 시간대별 응답에는 축제장
혼잡도만 포함되고 주변 1km 혼잡도는 포함되지 않습니다.

## 커뮤니티 제보 장소 정규화

`POST /api/v1/community/analyze`는 사용자가 입력한
`location`을 받습니다. 공통 장소 별칭과 오타 유사도를 이용해 같은 장소를
대표 장소명으로 통일합니다. 혼잡도는 사용자가 직접 선택하며, 동일 장소
판단과 제보 통합은 백엔드에서 처리합니다.

```json
{
  "location": "공연장"
}
```

장소를 추출한 경우의 응답입니다.

```json
{
  "original_location": "공연장",
  "normalized_location": "메인무대",
  "location_matched": true,
  "match_method": "alias"
}
```

장소를 특정할 수 없으면 정상 응답으로
`normalized_location`에 `null`을 반환합니다.

```json
{
  "original_location": "행사장",
  "normalized_location": null,
  "location_matched": false,
  "match_method": "unmatched"
}
```

KLUE-BERT 혼잡도 모델을 사용하는 별도 API는
`POST /api/v1/congestion/predict`입니다. 로컬에서 Docker 이미지를 빌드하기
전에 `git lfs pull`로 모델을 내려받습니다.

```bash
git lfs install
git lfs pull
docker compose up -d --build
```

## AWS EC2 배포

[`CI.yml`](.github/workflows/CI.yml)은 Git LFS에서 모델을 가져와 혼잡도 모델
두 개를 검증합니다. 이미지를 Docker Hub에 푸시한 뒤 digest를 해당 CI
실행의 artifact에 저장합니다. [`CD.yml`](.github/workflows/CD.yml)은 이
digest로 EC2의 `~/festival-ai`에서 `docker-compose.prod.yml`을 실행하고
컨테이너 상태를 확인합니다.

PR이 `main`에 병합되거나 `main`에 직접 푸시되면 CI가 시작되고, CI가
성공하면 CD가 자동으로 이어집니다. 두 파일이 기본 브랜치에 포함되면
Actions에서 `main`을 선택해 수동으로도 실행할 수 있습니다.

- **CI → Run workflow**는 이미지를 새로 빌드하고 푸시합니다. 성공하면 CD가 자동으로 이어집니다.
- **CD → Run workflow**는 현재 `main` 커밋의 가장 최근 성공한 CI가 올린 이미지를 재배포합니다. 성공한 CI가 없거나 digest artifact가 만료되었다면 CI를 먼저 실행합니다.

Docker Hub에 `<계정>/festival-ai`를 **Private**으로 만든 뒤 GitHub의
**Settings → Secrets and variables → Actions**에 아래 값을 등록합니다.

| Secret | 값 |
| --- | --- |
| `DOCKER_USERNAME`, `DOCKER_PASSWORD` | Docker Hub 계정명과 private 저장소 읽기·쓰기 액세스 토큰 |
| `SERVER_HOST`, `SERVER_USER`, `SERVER_SSH_KEY` | EC2 SSH 주소, 로그인 계정, 개인 키 전체 |
| `AI_ENV_FILE` | [.env.example](.env.example)에 맞춘 여러 줄의 `KEY=value`. 값은 따옴표 없이 입력 |
| `DOCKER_PULL_TOKEN` | 선택. EC2 전용 Docker Hub 읽기 토큰 |
| `AI_BIND_ADDRESS` | 선택. VPC 내 다른 호스트에서 호출하는 경우 AI 서버 EC2의 프라이빗 IP |

배포 대상은 Docker Engine과 Docker Compose 2.30 이상이 설치된 x86-64
EC2입니다. SSH 사용자는 `sudo -n docker`를 실행할 수 있어야 합니다. 배포 후 EC2에서
`curl -fsS http://127.0.0.1:8000/`으로 기본 구성의 상태를 확인할 수
있습니다. VPC 프라이빗 IP를 사용하면 해당 주소로 호출하고, EC2 보안
그룹에서 호출하는 호스트에만 TCP 8000 접근을 허용합니다.

## 주의

`data/processed/historical_training_data.csv`는 공공데이터포털 부산교통공사 시간대별 승하차인원을 축제별 주변 역 기준으로 변환한 학습 데이터입니다.
원천 CSV는 `data/raw/transit_ridership/`에 보관되고, 변환 과정은 `src/build_historical_training_data.py`에서 다시 실행할 수 있습니다.
`data/raw/visitor_counts/festival_attendance.csv`에는 공식 결산자료에서 확인한 연도별 실제 관객 수와 출처가 저장됩니다. 값이 있는 축제·연도는 고정 예상 방문객 대신 실제 관객 수를 학습 특성으로 사용하며, 공개 자료가 없는 연도는 임의로 채우지 않습니다.
`.env`에 `PUBLIC_DATA_SERVICE_KEY` 또는 `WEATHER_SERVICE_KEY`를 넣으면 공공데이터포털 기상청 ASOS 시간자료도 함께 받아서 `temperature`, `rain_mm`, `is_rain`에 실제 과거 날씨를 반영합니다.

## TourAPI 날짜 형식

한국관광공사 TourAPI의 행사/축제 날짜는 `YYYYMMDD` 형식입니다.

```json
{
  "eventstartdate": "20250801",
  "eventenddate": "20250803"
}
```

프로젝트 내부에서는 시작일과 종료일 차이로 `days`를 자동 계산해서 예측에 사용합니다. 따라서 2일, 3일, 10일 축제처럼 기간이 달라도 같은 방식으로 처리합니다.

장소 정규화 요청은 `location` 하나만 받습니다. 백엔드는 소속 축제 정보를 별도로 유지하고, 같은 축제 안에서만 대표 장소명이 같은 제보를 묶어야 합니다. 이 API는 등록된 별칭에 따른 이름 통일이며 실제 위치의 동일성을 보장하지 않습니다.
