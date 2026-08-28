import pandas as pd
import pytest

from src.build_historical_training_data import (
    HOURS,
    _area_hourly_for_period,
    build_area_proxy_training_rows,
    clear_unobserved_area_proxy_features,
    normalize_hourly_area_source,
    scale_scores,
)
from src.config import (
    AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
    CURRENT_FESTIVAL_AREA_NAMES,
    FOOD_CAFE_MODEL_CATEGORY,
)
from src.predict import predict_dataframe
from src.train_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    apply_festival_recent_hour_profiles,
    balanced_category_weights,
    build_festival_recent_hour_profiles,
    evaluate_by_place_category,
    evaluate_by_festival,
    validate_training_data,
)


def test_scale_scores_does_not_use_other_years_for_normalization():
    df = pd.DataFrame(
        [
            {"festival_id": "f", "target_type": "festival", "source_year": 2022, "source_metro_count": 1},
            {"festival_id": "f", "target_type": "festival", "source_year": 2022, "source_metro_count": 2},
            {"festival_id": "f", "target_type": "festival", "source_year": 2025, "source_metro_count": 1000},
        ]
    )
    for source in ("bus", "road", "footfall"):
        df[f"source_{source}_count"] = pd.NA

    result = scale_scores(df)

    first_2022_score = result.loc[0, "congestion_score"]
    max_2022_score = result.loc[1, "congestion_score"]

    assert first_2022_score == 60.0
    assert max_2022_score == 100.0


def test_training_validation_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_training_data(pd.DataFrame({"date": ["2025-01-01"]}))


def _valid_mobility_training_row() -> dict[str, object]:
    row: dict[str, object] = {
        "date": "2025-01-01",
        "festival_id": "test_festival",
        "label_type": "mobility_proxy",
        "congestion_score": 50.0,
        "festival_name": "테스트 축제",
        "target_type": "nearby",
        "place_category": "교통",
        "label_scope": "",
        "source_observation_period": "",
        "source_area_name": "",
        "label_source": "",
        "label_calibration": "",
    }
    row.update({column: 0.0 for column in NUMERIC_FEATURES})
    return row


def test_training_validation_rejects_unknown_label_type():
    row = _valid_mobility_training_row()
    row["label_type"] = "unknown_proxy"

    with pytest.raises(ValueError, match="unsupported label_type"):
        validate_training_data(pd.DataFrame([row]))


def test_training_validation_rejects_shared_category_with_mobility_label():
    row = _valid_mobility_training_row()
    row["place_category"] = FOOD_CAFE_MODEL_CATEGORY

    with pytest.raises(
        ValueError,
        match="must use area_activity_proxy",
    ):
        validate_training_data(pd.DataFrame([row]))


def test_normalize_hourly_area_source_rejects_invalid_observations():
    source = pd.DataFrame(
        [
            {
                "기준년월": 202413,
                "행정동명": "사하구 다대1동",
                "시간대": "19시",
                "평균이용건수": 10,
            }
        ]
    )

    with pytest.raises(ValueError, match="invalid rows"):
        normalize_hourly_area_source(
            source,
            count_column="평균이용건수",
            source_name="card_hourly",
        )


def test_area_proxy_rows_are_not_duplicated_per_event_day_or_place():
    hourly_rows = [
        {
            "source_observation_period": 202407,
            "source_area_name": "사하구 다대1동",
            "hour": hour,
            "count": 100 + hour,
        }
        for hour in HOURS
    ]
    living_rows = [
        {
            "source_observation_period": 202407,
            "source_area_name": "사하구 다대1동",
            "hour": hour,
            "count": 1000 + hour * 2,
        }
        for hour in HOURS
    ]
    industry_rows = [
        {
            "source_observation_period": 202407,
            "source_area_name": "사하구 다대1동",
            "industry": "음식/주점",
            "count": 500,
        }
    ]

    rows, metadata = build_area_proxy_training_rows(
        {
            "card_hourly": pd.DataFrame(hourly_rows),
            "living_population_hourly": pd.DataFrame(living_rows),
            "card_industry": pd.DataFrame(industry_rows),
        }
    )

    assert len(rows) == len(HOURS)
    assert set(rows["place_category"]) == {FOOD_CAFE_MODEL_CATEGORY}
    assert rows["date"].nunique() == 1
    assert rows["date"].iloc[0] == "2024-07-26"
    assert rows["source_venue"].eq("다대포해수욕장").all()
    assert rows["label_type"].eq("area_activity_proxy").all()
    assert rows["distance_m"].isna().all()
    assert rows["congestion_score"].between(0, 100).all()
    assert not rows.duplicated(
        [
            "festival_id",
            "source_observation_period",
            "hour",
        ]
    ).any()
    assert len(metadata) == 1
    assert metadata.iloc[0]["generated_training_rows"] == len(HOURS)
    cleared_rows = clear_unobserved_area_proxy_features(rows)
    for column in AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES:
        assert cleared_rows[column].isna().all()


def test_multi_venue_area_activity_uses_mean_not_sum():
    card = pd.DataFrame(
        [
            {
                "source_observation_period": 202308,
                "source_area_name": area,
                "hour": hour,
                "count": count,
            }
            for area, count in (
                ("해운대구 우1동", 100),
                ("사하구 다대1동", 300),
            )
            for hour in HOURS
        ]
    )
    living = card.assign(count=card["count"] * 10)

    rows, matched = _area_hourly_for_period(
        card_hourly=card,
        living_hourly=living,
        area_names=("해운대구 우1동", "사하구 다대1동"),
        observation_period=202308,
        festival_id="busan_sea_festival",
    )

    assert matched == len(HOURS) * 4
    assert rows["source_area_card_count"].eq(200).all()
    assert rows["source_area_visit_population"].eq(2000).all()


def test_area_proxy_reuses_training_year_calibration_for_2025():
    card_rows = []
    living_rows = []
    industry_rows = []
    for period, factor in ((202407, 1.0), (202508, 0.5)):
        for hour in HOURS:
            card_rows.append(
                {
                    "source_observation_period": period,
                    "source_area_name": "사하구 다대1동",
                    "hour": hour,
                    "count": (100 + hour) * factor,
                }
            )
            living_rows.append(
                {
                    "source_observation_period": period,
                    "source_area_name": "사하구 다대1동",
                    "hour": hour,
                    "count": (1000 + hour * 2) * factor,
                }
            )
        industry_rows.append(
            {
                "source_observation_period": period,
                "source_area_name": "사하구 다대1동",
                "industry": "음식/주점",
                "count": 500 * factor,
            }
        )

    rows, _ = build_area_proxy_training_rows(
        {
            "card_hourly": pd.DataFrame(card_rows),
            "living_population_hourly": pd.DataFrame(living_rows),
            "card_industry": pd.DataFrame(industry_rows),
        }
    )
    rows["year"] = rows["source_observation_period"].astype(str).str[:4]
    max_by_year = rows.groupby("year")["congestion_score"].max()

    assert max_by_year["2025"] < max_by_year["2024"]
    assert rows["label_calibration"].nunique() == 1


def test_category_weights_give_each_category_equal_total_weight():
    categories = pd.Series(["교통"] * 10 + ["음식"] * 2 + ["카페"])
    weights = balanced_category_weights(categories)

    totals = weights.groupby(categories).sum()
    assert totals.max() == pytest.approx(totals.min())


def test_category_evaluation_reports_missing_parking_labels():
    df = pd.DataFrame(
        {
            "place_category": [
                "교통",
                FOOD_CAFE_MODEL_CATEGORY,
                "교통",
                FOOD_CAFE_MODEL_CATEGORY,
            ],
            "label_type": [
                "mobility_proxy",
                "area_activity_proxy",
                "mobility_proxy",
                "area_activity_proxy",
            ],
        }
    )
    train_mask = pd.Series([True, True, False, False])
    evaluation_mask = ~train_mask

    result = evaluate_by_place_category(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
        y_test=pd.Series([40.0, 50.0], index=[2, 3]),
        predictions=[42.0, 49.0],
    )

    assert result["교통"]["status"] == "evaluated"
    assert result[FOOD_CAFE_MODEL_CATEGORY]["status"] == "evaluated"
    assert result["주차"]["status"] == "no_historical_labels"


def test_festival_evaluation_reports_each_supported_festival():
    df = pd.DataFrame(
        {
            "festival_id": [
                "busan_sea_festival",
                "busan_rock_festival",
                "busan_sea_festival",
                "busan_rock_festival",
            ],
            "festival_name": [
                "부산바다축제",
                "부산국제록페스티벌",
                "부산바다축제",
                "부산국제록페스티벌",
            ],
            "label_type": ["mobility_proxy"] * 4,
        }
    )
    train_mask = pd.Series([True, True, False, False])
    evaluation_mask = ~train_mask

    result = evaluate_by_festival(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
        y_test=pd.Series([40.0, 70.0], index=[2, 3]),
        predictions=[42.0, 65.0],
    )

    assert result["busan_sea_festival"]["status"] == "evaluated"
    assert result["busan_sea_festival"]["mae"] == 2.0
    assert result["busan_rock_festival"]["mae"] == 5.0
    assert result["busan_film_festival"]["status"] == "no_historical_labels"


def test_sea_profile_uses_latest_same_venue_year_and_blends_predictions():
    rows = []
    for target_type in ("festival", "nearby"):
        for hour in range(8, 24):
            rows.append(
                {
                    "festival_id": "busan_sea_festival",
                    "date": "2024-07-26",
                    "source_venue": "다대포해수욕장",
                    "label_type": "mobility_proxy",
                    "target_type": target_type,
                    "hour": hour,
                    "congestion_score": float(hour + 20),
                }
            )
    # An older multi-beach row must not contaminate the current venue profile.
    rows.append(
        {
            "festival_id": "busan_sea_festival",
            "date": "2023-08-01",
            "source_venue": "해운대해수욕장|다대포해수욕장",
            "label_type": "mobility_proxy",
            "target_type": "festival",
            "hour": 8,
            "congestion_score": 100.0,
        }
    )
    profiles = build_festival_recent_hour_profiles(pd.DataFrame(rows))

    profile = profiles["busan_sea_festival"]
    assert profile["source_year"] == 2024
    assert profile["source_venue"] == "다대포해수욕장"
    assert profile["training_rows"] == 32
    assert profile["hourly_scores"]["festival"][8] == 28.0

    evaluation_rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "target_type": "festival",
                "hour": 8,
            },
            {
                "festival_id": "busan_rock_festival",
                "target_type": "festival",
                "hour": 8,
            },
        ],
        index=[10, 11],
    )
    blended = apply_festival_recent_hour_profiles(
        evaluation_rows,
        [10.0, 20.0],
        profiles,
    )

    assert blended.loc[10] == 19.0
    assert blended.loc[11] == 20.0


class _RecordingPipeline:
    def __init__(self):
        self.last_input = None

    def predict(self, frame):
        self.last_input = frame.copy()
        return [10.0] * len(frame)


def test_recent_profile_bundle_blends_and_malformed_profile_falls_back():
    row = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "target_type": "festival",
                "place_category": "festival_site",
                "hour": 19,
                "distance_m": 0,
            }
        ]
    )
    base_bundle = {
        "pipeline": _RecordingPipeline(),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    valid_bundle = {
        **base_bundle,
        "festival_recent_hour_profiles": {
            "busan_sea_festival": {
                "blend_weight": 0.5,
                "hourly_scores": {"festival": {19: 90.0}},
            }
        },
    }

    blended = predict_dataframe(row, valid_bundle).iloc[0]
    assert blended["congestion_score"] == 50.0
    assert blended["congestion_source"] == (
        "festival_congestion_model_recent_same_venue_profile"
    )

    malformed_bundle = {
        **base_bundle,
        "festival_recent_hour_profiles": {
            "busan_sea_festival": {
                "blend_weight": "invalid",
                "hourly_scores": {"festival": {19: 90.0}},
            }
        },
    }
    fallback = predict_dataframe(row, malformed_bundle).iloc[0]
    assert fallback["congestion_score"] == 10.0
    assert fallback["congestion_source"] == "festival_congestion_model"


def test_food_cafe_prediction_uses_shared_area_profile_and_ignores_distance():
    pipeline = _RecordingPipeline()
    area_name = CURRENT_FESTIVAL_AREA_NAMES["busan_sea_festival"]
    bundle = {
        "pipeline": pipeline,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "food_cafe_prediction_method": "festival_hour_historical_profile",
        "food_cafe_area_profile": {
            "busan_sea_festival": {
                area_name: {19: 55.0},
            }
        },
    }
    rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "place_category": "음식",
                "hour": 19,
                "distance_m": 100,
            },
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "place_category": "카페",
                "hour": 19,
                "distance_m": 900,
            },
        ]
    )

    result = predict_dataframe(rows, bundle)

    assert result["place_category"].tolist() == ["음식", "카페"]
    assert result["distance_m"].tolist() == [100, 900]
    assert result["congestion_score"].tolist() == [55.0, 55.0]
    assert result["congestion_source"].eq(
        "busan_area_activity_profile"
    ).all()
    assert pipeline.last_input is None


def test_food_cafe_prediction_does_not_use_tree_when_profile_is_missing():
    pipeline = _RecordingPipeline()
    rows = pd.DataFrame(
        [{
            "festival_id": "busan_sea_festival",
            "festival_name": "부산바다축제",
            "place_category": "음식",
            "hour": 0,
            "distance_m": 100,
        }]
    )
    result = predict_dataframe(
        rows,
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "food_cafe_prediction_method": "festival_hour_historical_profile",
            "food_cafe_area_profile": {},
        },
    )

    assert pd.isna(result.iloc[0]["congestion_score"])
    assert result.iloc[0]["congestion_level"] == "정보 없음"
    assert result.iloc[0]["congestion_measurement_type"] == "unavailable"
    assert pipeline.last_input is None


@pytest.mark.parametrize(
    "category",
    ["관광", "gas station", "police station"],
)
def test_unsupported_nearby_category_is_not_sent_to_tree_model(category):
    pipeline = _RecordingPipeline()
    rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "target_type": "nearby",
                "place_category": category,
                "hour": 19,
                "distance_m": 100,
            }
        ]
    )

    result = predict_dataframe(
        rows,
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
    )

    assert pd.isna(result.iloc[0]["congestion_score"])
    assert result.iloc[0]["congestion_level"] == "정보 없음"
    assert result.iloc[0]["congestion_measurement_type"] == "unavailable"
    assert result.iloc[0]["congestion_source"] == "unsupported_place_category"
    assert result.iloc[0]["congestion_confidence"] == "none"
    assert pipeline.last_input is None


@pytest.mark.parametrize(
    "category",
    ["대중교통", "지하철", "SW8", "station", "subway station"],
)
def test_transport_aliases_are_normalized_to_trained_category(category):
    pipeline = _RecordingPipeline()
    rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "target_type": "nearby",
                "place_category": category,
                "hour": 19,
                "distance_m": 300,
            }
        ]
    )

    result = predict_dataframe(
        rows,
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
    )

    assert result.iloc[0]["congestion_score"] == 10.0
    assert pipeline.last_input.iloc[0]["place_category"] == "교통"


def test_bus_stop_without_historical_profile_is_not_sent_to_subway_model():
    pipeline = _RecordingPipeline()
    rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "target_type": "nearby",
                "place_category": "버스정류장",
                "hour": 19,
                "distance_m": 300,
            }
        ]
    )

    result = predict_dataframe(
        rows,
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
    )

    assert pd.isna(result.iloc[0]["congestion_score"])
    assert result.iloc[0]["congestion_measurement_type"] == "unavailable"
    assert result.iloc[0]["congestion_source"] == (
        "bus_boarding_profile_unavailable"
    )
    assert result.iloc[0]["congestion_confidence"] == "none"
    assert pipeline.last_input is None


def test_bus_stop_uses_historical_boarding_profile_when_available():
    pipeline = _RecordingPipeline()
    rows = pd.DataFrame(
        [
            {
                "festival_id": "busan_sea_festival",
                "festival_name": "부산바다축제",
                "target_type": "nearby",
                "place_category": "버스정류장",
                "historical_bus_profile_score": 43.2,
                "hour": 19,
                "distance_m": 300,
            }
        ]
    )

    result = predict_dataframe(
        rows,
        {
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
    )

    assert result.iloc[0]["congestion_score"] == 43.2
    assert result.iloc[0]["congestion_measurement_type"] == "proxy"
    assert result.iloc[0]["congestion_source"] == (
        "bus_boarding_profile_20230731"
    )
    assert result.iloc[0]["congestion_confidence"] == "low"
    assert pipeline.last_input is None
