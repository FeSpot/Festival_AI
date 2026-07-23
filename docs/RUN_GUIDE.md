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

`.env` 파일을 열고 `TOUR_API_KEY`에 공공데이터포털 서비스키를 넣습니다.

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

API는 다음 범위만 허용합니다.

- 축제: 부산바다축제, 부산국제록페스티벌, 부산국제영화제
- 축제 기간: 최대 14일
- 주변 장소: 최대 100개, 축제장에서 1km 이내
- 시간별 날씨: 축제 기간과 운영 시간 안에서 최대 336개
- 중복 날짜 형식: 서로 같은 날짜일 때만 허용
- 메인 행사 시간: 축제 운영 시간 안에서만 허용
- 좌표: 경도 -180~180, 위도 -90~90

## 10. AI 담당자가 추가로 해야 할 일

- 한국관광공사 OpenAPI 연결 확인
- 주변 1km 장소 데이터 저장
- 실제 방문자/혼잡도 기준 데이터 수집
- 규칙 기반 혼잡도 점수를 실제 데이터 기반으로 개선
