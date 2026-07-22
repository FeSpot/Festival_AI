import pandas as pd

from src.build_historical_training_data import scale_scores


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

