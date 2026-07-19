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

부산 축제를 예시로 수집하려면 아래처럼 실행합니다. 부산 지역 코드는 `6`입니다.

```powershell
python src/collect_tourapi.py --mode festivals --event-start-date 20260801 --event-end-date 20261231 --area-code 6
```

축제 좌표 기준 주변 1km 장소를 수집하려면 아래처럼 실행합니다.

```powershell
python src/collect_tourapi.py --mode nearby
```

## 7. 모델 학습

### 광안리 현장 센서 검증자료 만들기

광안리 일원의 일별 유동인구 센서 자료를 내려받고 부산불꽃축제의 평시 대비
증가율을 계산하려면 다음 명령을 실행합니다.

```powershell
python src/build_gwangalli_footfall.py
```

최초 실행 시 공공데이터포털의 월별 과거 자료를
`data/raw/footfall/gwangalli/`에 CSV로 보관합니다. 이후 실행은 저장된 원본을
재사용하며, 최신 원본을 다시 받으려면 `--refresh`를 붙입니다.

생성 파일은 다음과 같습니다.

- `data/processed/gwangalli_daily_footfall.csv`: 날짜별 센서 유동인구
- `data/processed/gwangalli_event_uplift.csv`: 같은 연·월·요일 비축제일 중앙값,
  축제 순증 유동인구, 증가율 및 혼잡 배수

센서 구간 사이에 중복 집계가 가능하므로 이 값은 절대 관객 수가 아닙니다.
측정 장비 오류와 미집계 값은 원본처럼 결측치로 유지합니다.

`build_historical_training_data.py`는 부산불꽃축제 날짜의 순증 유동인구를
시간대별 학습 행에 실측 혼잡도 채널로 결합합니다. 일별 센서값 자체로 시간대별
분포를 만들지 않고, 금련산역·광안역 승하차량으로 시간대 변화 형태를 유지합니다.
따라서 센서 자료는 미래 입력 특성이 아니라 `congestion_score` 학습 정답을
보정하며, 절대 관객 수로 사용되지 않습니다.

해운대관광안내소 센서 자료는 2022년부터 원천 수집이 중단됐으므로 현재 학습
자료에는 넣지 않고 과거 시간대 패턴을 확인하는 보조자료로만 취급합니다.

```powershell
python src/train_model.py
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

## 10. AI 담당자가 추가로 해야 할 일

- 실제 부산 축제 장소 좌표 정리
- 한국관광공사 OpenAPI 연결 확인
- 주변 1km 장소 데이터 저장
- 실제 방문자/혼잡도 기준 데이터 수집
- 규칙 기반 혼잡도 점수를 실제 데이터 기반으로 개선
