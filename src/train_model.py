"""혼잡도 예측 모델 학습 코드"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CURRENT_FESTIVAL_AREA_NAMES,
        FOOD_CAFE_MODEL_CATEGORY,
        MODEL_DIR,
        MODEL_PATH,
        MODEL_SCHEMA_VERSION,
        PROCESSED_DIR,
        SUPPORTED_FESTIVALS,
    )
except ImportError:
    from config import (
        AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES,
        CURRENT_FESTIVAL_AREA_NAMES,
        FOOD_CAFE_MODEL_CATEGORY,
        MODEL_DIR,
        MODEL_PATH,
        MODEL_SCHEMA_VERSION,
        PROCESSED_DIR,
        SUPPORTED_FESTIVALS,
    )


TARGET = "congestion_score"

TRAINING_DATA_PATH = PROCESSED_DIR / "historical_training_data.csv"
EVALUATION_PATH = PROCESSED_DIR / "model_evaluation.json"

NUMERIC_FEATURES = [
    "festival_day",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_lunch_time",
    "is_dinner_time",
    "is_night_time",
    "is_opening_time",
    "is_closing_time",
    "is_main_event_time",
    "temperature",
    "rain_mm",
    "is_rain",
    "distance_m",
]

CATEGORICAL_FEATURES = [
    "festival_name",
    "target_type",      # festival 또는 nearby
    "place_category",   # 주변 장소 유형
]

EVALUATION_CATEGORIES = (
    "festival_site",
    "교통",
    FOOD_CAFE_MODEL_CATEGORY,
    "주차",
)

# 부산바다축제는 2024년부터 다대포 단일 장소로 운영돼, 2022~2023년
# 다지역(해운대·광안리·다대포) 패턴만으로는 현재 장소를 잘 설명하지 못합니다.
# 전역 ExtraTrees의 안정성과 가장 최근 동일 장소의 시간대 패턴을 같은 비중으로
# 결합합니다. 최신 연도 holdout 때는 2024년만 프로필에 사용되므로 2025년 정보가
# 학습으로 유입되지 않습니다.
FESTIVAL_RECENT_PROFILE_CONFIG = {
    "busan_sea_festival": {
        "source_venue": "다대포해수욕장",
        "blend_weight": 0.5,
        "minimum_training_rows": 32,
    }
}


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("missing_distance", SimpleImputer(strategy="constant", fill_value=-1)),
            ("scale", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = ExtraTreesRegressor(
        n_estimators=250,
        random_state=42,
        max_depth=12,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def load_training_data() -> pd.DataFrame:
    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {TRAINING_DATA_PATH}. "
            "Run `python src/build_historical_training_data.py` first."
        )

    print(f"training data: {TRAINING_DATA_PATH}")
    return pd.read_csv(TRAINING_DATA_PATH)


def validate_training_data(df: pd.DataFrame) -> None:
    required_columns = {
        "date",
        "festival_id",
        "label_type",
        TARGET,
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(
            f"Training data is missing required columns: {missing_columns}"
        )

    allowed_label_types = {"mobility_proxy", "area_activity_proxy"}
    label_types = df["label_type"].astype("string")
    invalid_label_types = label_types.isna() | ~label_types.isin(
        allowed_label_types
    )
    if invalid_label_types.any():
        invalid_values = sorted(
            {
                str(value)
                for value in df.loc[invalid_label_types, "label_type"].tolist()
            }
        )
        raise ValueError(
            "Training data contains unsupported label_type values: "
            f"{invalid_values}"
        )

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    proxy_rows = df["label_type"].eq("area_activity_proxy")
    columns_with_nulls: dict[str, int] = {}
    for column in feature_columns + [TARGET]:
        null_rows = df[column].isna()
        if column in AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES:
            null_rows &= ~proxy_rows
        if null_rows.any():
            columns_with_nulls[column] = int(null_rows.sum())
    if columns_with_nulls:
        raise ValueError(
            f"Training data contains missing values: {columns_with_nulls}"
        )

    if df.empty:
        raise ValueError("Training data is empty.")

    for column in NUMERIC_FEATURES + [TARGET]:
        numeric = pd.to_numeric(df[column], errors="coerce")
        invalid_numeric = df[column].notna() & (
            numeric.isna() | ~np.isfinite(numeric)
        )
        if invalid_numeric.any():
            raise ValueError(
                f"Training data contains invalid numeric values in {column}."
            )
    target = pd.to_numeric(df[TARGET], errors="coerce")
    if (~target.between(0, 100)).any():
        raise ValueError("Training target must be within the 0-100 range.")

    for column in AREA_PROXY_UNSUPPORTED_NUMERIC_FEATURES:
        if column in df.columns and (proxy_rows & df[column].notna()).any():
            raise ValueError(
                f"Area proxy rows must leave unobserved feature {column} empty."
            )
    required_area_provenance = (
        "label_scope",
        "source_observation_period",
        "source_area_name",
        "label_source",
        "label_calibration",
    )
    for column in required_area_provenance:
        if column not in df.columns:
            raise ValueError(
                f"Training data is missing area provenance column: {column}"
            )
        missing_area_provenance = proxy_rows & (
            df[column].isna()
            | df[column].astype(str).str.strip().eq("")
        )
        if missing_area_provenance.any():
            raise ValueError(
                f"Area proxy rows are missing provenance in {column}."
            )
    invalid_area_category = proxy_rows & ~df["place_category"].astype(str).eq(
        FOOD_CAFE_MODEL_CATEGORY
    )
    if invalid_area_category.any():
        raise ValueError(
            "Area proxy rows must use the shared food/cafe model category."
        )
    invalid_shared_category_label = (
        df["place_category"].astype(str).eq(FOOD_CAFE_MODEL_CATEGORY)
        & ~proxy_rows
    )
    if invalid_shared_category_label.any():
        raise ValueError(
            "Shared food/cafe category rows must use area_activity_proxy."
        )

    recent_profile_rows = (
        df["festival_id"].astype(str).isin(FESTIVAL_RECENT_PROFILE_CONFIG)
        & df["label_type"].eq("mobility_proxy")
    )
    if recent_profile_rows.any():
        if "source_venue" not in df.columns:
            raise ValueError(
                "Training data is missing source_venue provenance required "
                "for the festival recent-place profile."
            )
        missing_source_venue = recent_profile_rows & (
            df["source_venue"].isna()
            | df["source_venue"].astype(str).str.strip().eq("")
        )
        if missing_source_venue.any():
            raise ValueError(
                "Festival recent-place rows are missing source_venue provenance."
            )

    distance = pd.to_numeric(df["distance_m"], errors="coerce")
    invalid_distance = (
        (df["distance_m"].notna() & distance.isna())
        | (distance.notna() & ~distance.between(0, 1000))
    )
    if invalid_distance.any():
        raise ValueError(
            "Training data contains distance_m outside the 0-1000m range."
        )


def split_by_latest_year(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, list[int], int]:
    """Use every year before the latest for training and the latest for evaluation."""
    if "date" not in df.columns:
        raise ValueError("Training data must contain a 'date' column for yearly evaluation.")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        invalid_rows = int(parsed_dates.isna().sum())
        raise ValueError(f"Training data contains {invalid_rows} invalid date value(s).")

    years = parsed_dates.dt.year.astype(int)
    available_years = sorted(years.unique().tolist())
    if len(available_years) < 2:
        raise ValueError("Yearly evaluation requires training data from at least two years.")

    evaluation_year = available_years[-1]
    training_years = available_years[:-1]
    train_mask = years < evaluation_year
    evaluation_mask = years == evaluation_year
    return train_mask, evaluation_mask, training_years, evaluation_year


def balanced_category_weights(categories: pd.Series) -> pd.Series:
    """Give each represented place category equal total training weight."""
    normalized = categories.fillna("unknown").astype(str)
    counts = normalized.value_counts()
    category_count = len(counts)
    if category_count == 0:
        return pd.Series(dtype=float, index=categories.index)
    total = len(normalized)
    weights = {
        category: total / (category_count * count)
        for category, count in counts.items()
    }
    return normalized.map(weights).astype(float)


def _regression_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {
        "evaluation_rows": int(len(actual)),
        "mae": None,
        "r2": None,
    }
    if actual.empty:
        return metrics
    metrics["mae"] = float(mean_absolute_error(actual, predicted))
    if len(actual) >= 2 and actual.nunique() >= 2:
        metrics["r2"] = float(r2_score(actual, predicted))
    return metrics


def evaluate_by_place_category(
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    evaluation_mask: pd.Series,
    y_test: pd.Series,
    predictions: object,
) -> dict[str, dict[str, object]]:
    """Report real holdout coverage instead of an in-sample category score."""
    evaluation_rows = df.loc[evaluation_mask, ["place_category"]].copy()
    evaluation_rows["actual"] = y_test.to_numpy()
    evaluation_rows["predicted"] = predictions
    label_types = (
        df["label_type"].fillna("unknown").astype(str)
        if "label_type" in df.columns
        else pd.Series("unknown", index=df.index)
    )

    categories = list(EVALUATION_CATEGORIES)
    categories.extend(
        category
        for category in sorted(df["place_category"].astype(str).unique())
        if category not in categories
    )
    result: dict[str, dict[str, object]] = {}
    for category in categories:
        train_category = train_mask & df["place_category"].astype(str).eq(category)
        evaluation_category = evaluation_rows["place_category"].astype(str).eq(
            category
        )
        category_metrics = _regression_metrics(
            evaluation_rows.loc[evaluation_category, "actual"],
            evaluation_rows.loc[evaluation_category, "predicted"],
        )
        training_rows = int(train_category.sum())
        total_rows = int(df["place_category"].astype(str).eq(category).sum())
        if total_rows == 0:
            status = "no_historical_labels"
        elif training_rows == 0:
            status = "no_training_rows"
        elif category_metrics["evaluation_rows"] == 0:
            status = "no_evaluation_rows"
        else:
            status = "evaluated"
        result[category] = {
            "status": status,
            "training_rows": training_rows,
            "total_rows": total_rows,
            "label_types": sorted(
                label_types.loc[
                    df["place_category"].astype(str).eq(category)
                ].unique().tolist()
            ),
            **category_metrics,
        }
    return result


def evaluate_by_festival(
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    evaluation_mask: pd.Series,
    y_test: pd.Series,
    predictions: object,
) -> dict[str, dict[str, object]]:
    """Report holdout metrics for every supported festival independently."""
    evaluation_rows = df.loc[
        evaluation_mask,
        ["festival_id", "festival_name"],
    ].copy()
    evaluation_rows["actual"] = y_test.to_numpy()
    evaluation_rows["predicted"] = predictions
    label_types = df["label_type"].fillna("unknown").astype(str)

    festival_ids = list(SUPPORTED_FESTIVALS)
    festival_ids.extend(
        festival_id
        for festival_id in sorted(df["festival_id"].astype(str).unique())
        if festival_id not in festival_ids
    )
    result: dict[str, dict[str, object]] = {}
    for festival_id in festival_ids:
        all_festival_rows = df["festival_id"].astype(str).eq(festival_id)
        train_festival = train_mask & all_festival_rows
        evaluation_festival = evaluation_rows["festival_id"].astype(str).eq(
            festival_id
        )
        metrics = _regression_metrics(
            evaluation_rows.loc[evaluation_festival, "actual"],
            evaluation_rows.loc[evaluation_festival, "predicted"],
        )
        training_rows = int(train_festival.sum())
        total_rows = int(all_festival_rows.sum())
        if total_rows == 0:
            status = "no_historical_labels"
        elif training_rows == 0:
            status = "no_training_rows"
        elif metrics["evaluation_rows"] == 0:
            status = "no_evaluation_rows"
        else:
            status = "evaluated"
        names = sorted(
            df.loc[all_festival_rows, "festival_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        result[festival_id] = {
            "festival_name": (
                names[0]
                if names
                else SUPPORTED_FESTIVALS.get(festival_id)
            ),
            "status": status,
            "training_rows": training_rows,
            "total_rows": total_rows,
            "label_types": sorted(
                label_types.loc[all_festival_rows].unique().tolist()
            ),
            **metrics,
        }
    return result


def build_festival_recent_hour_profiles(
    df: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Build each configured festival profile from its latest same-venue year."""
    if df.empty:
        return {}
    parsed_years = pd.to_datetime(df["date"], errors="coerce").dt.year
    profiles: dict[str, dict[str, object]] = {}
    for festival_id, config in FESTIVAL_RECENT_PROFILE_CONFIG.items():
        if "source_venue" not in df.columns:
            continue
        eligible = df[
            df["festival_id"].astype(str).eq(festival_id)
            & df["source_venue"].astype(str).eq(config["source_venue"])
            & df["label_type"].astype(str).eq("mobility_proxy")
            & parsed_years.notna()
        ].copy()
        if eligible.empty:
            continue
        eligible["_source_year"] = parsed_years.loc[eligible.index].astype(int)
        latest_year = int(eligible["_source_year"].max())
        latest_rows = eligible[eligible["_source_year"].eq(latest_year)]
        if len(latest_rows) < int(config["minimum_training_rows"]):
            continue
        grouped = (
            latest_rows.groupby(["target_type", "hour"], as_index=False)[TARGET]
            .mean()
            .sort_values(["target_type", "hour"])
        )
        hourly_scores: dict[str, dict[int, float]] = {}
        for row in grouped.to_dict("records"):
            hourly_scores.setdefault(str(row["target_type"]), {})[
                int(row["hour"])
            ] = round(float(row[TARGET]), 3)
        profiles[festival_id] = {
            "method": "extra_trees_recent_same_venue_hour_profile_blend",
            "source_venue": str(config["source_venue"]),
            "source_year": latest_year,
            "training_rows": int(len(latest_rows)),
            "blend_weight": float(config["blend_weight"]),
            "hourly_scores": hourly_scores,
        }
    return profiles


def apply_festival_recent_hour_profiles(
    rows: pd.DataFrame,
    predictions: object,
    profiles: dict[str, dict[str, object]],
) -> pd.Series:
    """Blend model output with a latest same-venue hour profile where available."""
    result = pd.Series(
        np.array(predictions, dtype=float, copy=True),
        index=rows.index,
        dtype=float,
    )
    if rows.empty or not profiles:
        return result
    for festival_id, profile in profiles.items():
        festival_mask = rows["festival_id"].astype(str).eq(festival_id)
        if not festival_mask.any():
            continue
        hourly_scores = profile.get("hourly_scores", {})
        if not isinstance(hourly_scores, dict):
            continue
        profile_values = rows.loc[festival_mask].apply(
            lambda row: (
                hourly_scores.get(str(row["target_type"]), {}).get(
                    int(row["hour"])
                )
            ),
            axis=1,
        )
        profile_values = pd.to_numeric(profile_values, errors="coerce")
        usable = profile_values.notna()
        if not usable.any():
            continue
        usable_indexes = profile_values.index[usable]
        blend_weight = float(profile["blend_weight"])
        result.loc[usable_indexes] = (
            result.loc[usable_indexes] * (1 - blend_weight)
            + profile_values.loc[usable_indexes] * blend_weight
        )
    return result.clip(0, 100)


def build_area_hourly_profile(
    df: pd.DataFrame,
) -> dict[str, dict[str, dict[int, float]]]:
    """Learn the shared food/cafe baseline by festival area and hour."""
    area_rows = df[
        df["place_category"].astype(str).eq(FOOD_CAFE_MODEL_CATEGORY)
    ]
    if area_rows.empty:
        return {}
    grouped = (
        area_rows.groupby(
            ["festival_id", "source_area_name", "hour"],
            as_index=False,
        )[TARGET]
        .mean()
        .sort_values(["festival_id", "source_area_name", "hour"])
    )
    profile: dict[str, dict[str, dict[int, float]]] = {}
    for row in grouped.to_dict("records"):
        profile.setdefault(str(row["festival_id"]), {}).setdefault(
            str(row["source_area_name"]),
            {},
        )[int(row["hour"])] = round(float(row[TARGET]), 3)
    return profile


def _area_profile_predictions(
    rows: pd.DataFrame,
    profile: dict[str, dict[str, dict[int, float]]],
    fallback: float,
) -> pd.Series:
    if rows.empty:
        return pd.Series(index=rows.index, dtype=float)
    return rows.apply(
        lambda row: (
            profile.get(str(row["festival_id"]), {})
            .get(str(row["source_area_name"]), {})
            .get(int(row["hour"]), fallback)
        ),
        axis=1,
    ).astype(float)


def evaluate_area_hourly_profile(
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    evaluation_mask: pd.Series,
) -> dict[str, object]:
    """Evaluate the production food/cafe area profile on the latest year."""
    category = df["place_category"].astype(str)
    train_rows = df.loc[
        train_mask & category.eq(FOOD_CAFE_MODEL_CATEGORY)
    ]
    evaluation_rows = df.loc[
        evaluation_mask & category.eq(FOOD_CAFE_MODEL_CATEGORY)
    ]
    if train_rows.empty or evaluation_rows.empty:
        return {
            "status": "no_evaluation_rows",
            "training_rows": int(len(train_rows)),
            "evaluation_rows": int(len(evaluation_rows)),
            "mae": None,
            "r2": None,
        }

    profile = build_area_hourly_profile(train_rows)
    fallback = float(train_rows[TARGET].mean())
    predictions = _area_profile_predictions(
        evaluation_rows,
        profile,
        fallback,
    )
    metrics = _regression_metrics(evaluation_rows[TARGET], predictions)
    hour_only_profile = (
        train_rows.groupby("hour")[TARGET].mean().to_dict()
    )
    hour_only_predictions = evaluation_rows["hour"].map(
        hour_only_profile
    ).fillna(fallback)
    hour_only_metrics = _regression_metrics(
        evaluation_rows[TARGET],
        hour_only_predictions,
    )
    return {
        "status": "evaluated",
        "method": "festival_hour_historical_profile",
        "training_rows": int(len(train_rows)),
        **metrics,
        "hour_only_baseline": hour_only_metrics,
        "mae_improvement_over_hour_only": (
            float(hour_only_metrics["mae"]) - float(metrics["mae"])
        ),
        "r2_improvement_over_hour_only": (
            float(metrics["r2"]) - float(hour_only_metrics["r2"])
            if metrics["r2"] is not None
            and hour_only_metrics["r2"] is not None
            else None
        ),
    }


def train() -> None:
    df = load_training_data()
    validate_training_data(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    train_mask, evaluation_mask, training_years, evaluation_year = (
        split_by_latest_year(df)
    )
    area_rows = df["label_type"].eq("area_activity_proxy")
    tree_rows = ~area_rows
    tree_train_mask = train_mask & tree_rows
    tree_evaluation_mask = evaluation_mask & tree_rows
    X_train = X.loc[tree_train_mask]
    X_test = X.loc[tree_evaluation_mask]
    y_train = y.loc[tree_train_mask]
    y_test = y.loc[tree_evaluation_mask]

    print("evaluation strategy: latest-year holdout")
    training_year_labels = ", ".join(map(str, training_years))
    print(
        f"training years: {training_year_labels} "
        f"({int(train_mask.sum()):,} production rows)"
    )
    print(
        f"evaluation year: {evaluation_year} "
        f"({int(evaluation_mask.sum()):,} production rows)"
    )

    pipeline = build_pipeline()

    train_weights = balanced_category_weights(
        df.loc[tree_train_mask, "place_category"]
    )
    pipeline.fit(
        X_train,
        y_train,
        model__sample_weight=train_weights,
    )
    raw_tree_predictions = pipeline.predict(X_test)
    tree_mae = mean_absolute_error(y_test, raw_tree_predictions)
    tree_r2 = r2_score(y_test, raw_tree_predictions)
    evaluation_recent_profiles = build_festival_recent_hour_profiles(
        df.loc[tree_train_mask]
    )
    tree_predictions = apply_festival_recent_hour_profiles(
        df.loc[tree_evaluation_mask],
        raw_tree_predictions,
        evaluation_recent_profiles,
    )

    area_profile_evaluation = evaluate_area_hourly_profile(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
    )
    area_train = df.loc[train_mask & area_rows]
    area_evaluation = df.loc[evaluation_mask & area_rows]
    area_training_profile = build_area_hourly_profile(area_train)
    area_fallback = (
        float(area_train[TARGET].mean())
        if not area_train.empty
        else 0.0
    )
    area_predictions = _area_profile_predictions(
        area_evaluation,
        area_training_profile,
        area_fallback,
    )

    baseline_production_predictions = pd.Series(
        index=df.index[evaluation_mask],
        dtype=float,
    )
    baseline_production_predictions.loc[tree_evaluation_mask] = (
        raw_tree_predictions
    )
    baseline_production_predictions.loc[area_evaluation.index] = (
        area_predictions.to_numpy()
    )
    production_predictions = baseline_production_predictions.copy()
    production_predictions.loc[tree_evaluation_mask] = (
        tree_predictions.to_numpy()
    )
    if production_predictions.isna().any():
        missing = int(production_predictions.isna().sum())
        raise ValueError(
            f"Production evaluation has {missing} missing prediction(s)."
        )
    production_actual = y.loc[evaluation_mask]
    baseline_production_predictions = baseline_production_predictions.loc[
        production_actual.index
    ]
    production_predictions = production_predictions.loc[
        production_actual.index
    ]
    baseline_mae = mean_absolute_error(
        production_actual,
        baseline_production_predictions,
    )
    baseline_r2 = r2_score(
        production_actual,
        baseline_production_predictions,
    )
    mae = mean_absolute_error(production_actual, production_predictions)
    r2 = r2_score(production_actual, production_predictions)
    by_place_category = evaluate_by_place_category(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
        y_test=production_actual,
        predictions=production_predictions.to_numpy(),
    )
    by_festival_baseline = evaluate_by_festival(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
        y_test=production_actual,
        predictions=baseline_production_predictions.to_numpy(),
    )
    by_festival = evaluate_by_festival(
        df,
        train_mask=train_mask,
        evaluation_mask=evaluation_mask,
        y_test=production_actual,
        predictions=production_predictions.to_numpy(),
    )

    recent_profile_evaluation: dict[str, dict[str, object]] = {}
    raw_tree_series = pd.Series(
        raw_tree_predictions,
        index=df.index[tree_evaluation_mask],
        dtype=float,
    )
    for festival_id, profile in evaluation_recent_profiles.items():
        festival_evaluation = (
            tree_evaluation_mask
            & df["festival_id"].astype(str).eq(festival_id)
        )
        evaluation_rows = df.loc[festival_evaluation]
        if evaluation_rows.empty:
            continue
        raw_values = raw_tree_series.loc[evaluation_rows.index]
        blended_values = tree_predictions.loc[evaluation_rows.index]
        profile_only = dict(profile)
        profile_only["blend_weight"] = 1.0
        profile_values = apply_festival_recent_hour_profiles(
            evaluation_rows,
            raw_values,
            {festival_id: profile_only},
        )
        baseline_metrics = _regression_metrics(
            evaluation_rows[TARGET],
            raw_values,
        )
        profile_metrics = _regression_metrics(
            evaluation_rows[TARGET],
            profile_values,
        )
        blended_metrics = _regression_metrics(
            evaluation_rows[TARGET],
            blended_values,
        )
        recent_profile_evaluation[festival_id] = {
            "status": "evaluated",
            "method": profile["method"],
            "source_venue": profile["source_venue"],
            "source_year": profile["source_year"],
            "profile_training_rows": profile["training_rows"],
            "blend_weight": profile["blend_weight"],
            "evaluation_scope": "mobility_proxy_rows",
            "extra_trees_baseline": baseline_metrics,
            "recent_hour_profile_only": profile_metrics,
            "blended_model": blended_metrics,
            "mae_improvement_over_extra_trees": (
                float(baseline_metrics["mae"])
                - float(blended_metrics["mae"])
            ),
            "r2_improvement_over_extra_trees": (
                float(blended_metrics["r2"])
                - float(baseline_metrics["r2"])
                if blended_metrics["r2"] is not None
                and baseline_metrics["r2"] is not None
                else None
            ),
        }
    evaluated_categories = [
        metrics
        for metrics in by_place_category.values()
        if metrics["status"] == "evaluated"
    ]
    macro_mae = (
        float(
            sum(float(metrics["mae"]) for metrics in evaluated_categories)
            / len(evaluated_categories)
        )
        if evaluated_categories
        else None
    )
    r2_values = [
        float(metrics["r2"])
        for metrics in evaluated_categories
        if metrics["r2"] is not None
    ]
    macro_r2 = (
        float(sum(r2_values) / len(r2_values))
        if r2_values
        else None
    )

    # Refit on every available year after evaluation so the saved model uses
    # the latest observations as well.
    full_weights = balanced_category_weights(
        df.loc[tree_rows, "place_category"]
    )
    pipeline.fit(
        X.loc[tree_rows],
        y.loc[tree_rows],
        model__sample_weight=full_weights,
    )
    area_hourly_profile = build_area_hourly_profile(df)
    festival_recent_hour_profiles = build_festival_recent_hour_profiles(
        df.loc[tree_rows]
    )

    evaluation = {
        "strategy": "latest_year_holdout",
        "training_years": training_years,
        "evaluation_year": evaluation_year,
        "training_rows": int(train_mask.sum()),
        "evaluation_rows": int(evaluation_mask.sum()),
        "mae": float(mae),
        "r2": float(r2),
        "macro_mae": macro_mae,
        "macro_r2": macro_r2,
        "unblended_production_baseline": {
            "mae": float(baseline_mae),
            "r2": float(baseline_r2),
            "by_festival": by_festival_baseline,
        },
        "by_place_category": by_place_category,
        "by_festival": by_festival,
        "extra_trees": {
            "training_rows": len(X_train),
            "evaluation_rows": len(X_test),
            "mae": float(tree_mae),
            "r2": float(tree_r2),
            "category_weighting": "balanced_total_weight",
            "excluded_label_types": ["area_activity_proxy"],
        },
        "festival_model_supplements": recent_profile_evaluation,
        "food_cafe_area_profile": area_profile_evaluation,
        "production_components": {
            "festival_and_transport": (
                "extra_trees_with_configured_recent_same_venue_profiles"
            ),
            "food_and_cafe": "festival_hour_historical_profile",
            "parking": "fresh_live_observation_or_transport_access_proxy",
        },
    }
    data_limitations = {
        "food_cafe_labels": (
            "Busan administrative-dong monthly/hourly area activity "
            "baseline shared by food and cafe; not individual store "
            "occupancy or a festival-day observation."
        ),
        "parking_labels": (
            "No historical parking occupancy labels are present. "
            "Fresh live observations override a low-confidence transport "
            "access congestion proxy for the matching time slot."
        ),
        "busan_sea_festival": (
            "The venue changed from a multi-beach event in 2022-2023 to "
            "Dadaepo-only from 2024. The current model therefore blends the "
            "global tree with the latest same-venue hourly mobility profile; "
            "the score remains a relative mobility proxy, not attendance."
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "schema_version": MODEL_SCHEMA_VERSION,
            "pipeline": pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "food_cafe_area_profile": area_hourly_profile,
            "food_cafe_area_names": CURRENT_FESTIVAL_AREA_NAMES,
            "food_cafe_prediction_method": (
                "festival_hour_historical_profile"
            ),
            "festival_recent_hour_profiles": (
                festival_recent_hour_profiles
            ),
            "evaluation": evaluation,
            "data_limitations": data_limitations,
        },
        MODEL_PATH,
    )
    EVALUATION_PATH.write_text(
        json.dumps(
            {
                "evaluation": evaluation,
                "data_limitations": data_limitations,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("모델 학습 완료")
    print(f"저장 위치: {MODEL_PATH}")
    print(f"평가 결과: {EVALUATION_PATH}")
    print(f"production MAE: {mae:.2f}")
    print(f"production R2: {r2:.3f}")
    print(f"extra trees MAE: {tree_mae:.2f}")
    print(f"extra trees R2: {tree_r2:.3f}")
    for category, metrics in by_place_category.items():
        if metrics["status"] != "evaluated":
            print(f"{category}: {metrics['status']}")
            continue
        r2_label = (
            f"{float(metrics['r2']):.3f}"
            if metrics["r2"] is not None
            else "not_available"
        )
        print(
            f"{category}: MAE={float(metrics['mae']):.2f}, "
            f"R2={r2_label}, "
            f"rows={metrics['evaluation_rows']}"
        )
    for festival_id, metrics in by_festival.items():
        if metrics["status"] != "evaluated":
            print(f"{festival_id}: {metrics['status']}")
            continue
        r2_label = (
            f"{float(metrics['r2']):.3f}"
            if metrics["r2"] is not None
            else "not_available"
        )
        print(
            f"{festival_id}: MAE={float(metrics['mae']):.2f}, "
            f"R2={r2_label}, rows={metrics['evaluation_rows']}"
        )


if __name__ == "__main__":
    train()
