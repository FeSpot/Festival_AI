# 주차 실측 스냅샷

이 폴더에는 부산 공영주차장 실시간 점유 관측값을 시간순으로 축적합니다.
과거 값을 추정해서 채우지 않으며, 갱신 시각 기준으로 신선한 값만 저장합니다.

```powershell
python -m src.collect_parking_history
```

기본 출력은 `parking_occupancy_snapshots.csv`입니다. 같은 `parking_id`와
`updated_at` 조합은 한 번만 저장됩니다. 공식 OpenAPI 키가 있으면 환경변수
`PARKING_SERVICE_KEY`에 설정하며, 키가 없거나 공식 API 결과가 없으면 기존
공개 주차 현황 fallback을 사용합니다.

지속적인 학습 데이터를 만들려면 작업 스케줄러나 cron에서 5~10분 간격으로
명령을 실행하세요. 생성 CSV는 실시간 데이터 파일이라 Git에는 포함하지
않습니다.
