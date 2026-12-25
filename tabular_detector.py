
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# TRANSPARENT TABULAR STATISTICAL SCREENING
# Does NOT claim to classify data as genuine or fabricated.
# ============================================================


def grim_test(mean, n, scale_min=1, scale_max=5, decimals=2):
    if n <= 0:
        return False

    possible_means = {
        round(total / n, decimals)
        for total in range(n * scale_min, n * scale_max + 1)
    }

    return round(mean, decimals) in possible_means


def sprite_test(mean, sd, n, scale_min=1, scale_max=5, trials=100):
    if n < 2 or pd.isna(sd):
        return False

    tolerance = 0.05

    for _ in range(trials):
        sample = np.random.randint(scale_min, scale_max + 1, size=n)
        diff = round(mean * n) - sample.sum()

        max_adjustments = n * (scale_max - scale_min)

        for _ in range(max_adjustments):
            if diff == 0:
                break

            idx = np.random.randint(n)
            direction = 1 if diff > 0 else -1

            if scale_min <= sample[idx] + direction <= scale_max:
                sample[idx] += direction
                diff -= direction

        if diff == 0:
            if (
                abs(np.mean(sample) - mean) < tolerance
                and abs(np.std(sample, ddof=1) - sd) < tolerance
            ):
                return True

    return False


def duplicate_row_rate(df):
    if len(df) == 0:
        return 0.0
    return float(df.duplicated().mean())


def rounding_rate(series):
    values = series.dropna()

    if len(values) == 0:
        return 0.0

    return float(np.isclose(values, np.round(values)).mean())


def extract_features(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    features = {}

    features["sample_size"] = len(df)
    features["numeric_columns"] = len(numeric_cols)
    features["duplicate_row_rate"] = duplicate_row_rate(df)

    if len(numeric_cols) == 0:
        return features

    rounding_scores = []
    grim_failures = []
    sprite_failures = []
    likert_count = 0

    for col in numeric_cols:
        data = df[col].dropna()

        if len(data) == 0:
            continue

        rounding_scores.append(rounding_rate(data))

        # GRIM and SPRITE are only assessed for integer
        # response data on a 1-5 scale.
        if (
            np.allclose(data, np.round(data))
            and data.min() >= 1
            and data.max() <= 5
            and len(data) >= 2
        ):
            likert_count += 1

            grim_failures.append(
                not grim_test(data.mean(), len(data))
            )

            sprite_failures.append(
                not sprite_test(
                    data.mean(),
                    data.std(ddof=1),
                    len(data),
                    trials=100
                )
            )

    features["rounding_rate_mean"] = (
        float(np.mean(rounding_scores))
        if rounding_scores else 0.0
    )

    features["likert_columns_tested"] = likert_count

    features["grim_fail_rate"] = (
        float(np.mean(grim_failures))
        if grim_failures else 0.0
    )

    features["sprite_fail_rate"] = (
        float(np.mean(sprite_failures))
        if sprite_failures else 0.0
    )

    return features


def predict_csv(csv_path):

    # Automatically detect common delimiters.
    df = pd.read_csv(csv_path, sep=None, engine="python")

    if df.empty:
        raise ValueError("The CSV contains no data rows.")

    # Keep numeric columns for statistical screening.
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    numeric_df = numeric_df.dropna(how="all")

    if numeric_df.empty:
        raise ValueError("No usable numeric columns found in CSV.")

    # Remove columns containing no usable values.
    numeric_df = numeric_df.dropna(axis=1, how="all")

    if numeric_df.empty:
        raise ValueError("No usable numeric data found in CSV.")

    features = extract_features(numeric_df)

    # This is a transparent screening indicator,
    # not a trained probability of fabrication.
    available_scores = [
        features["duplicate_row_rate"],
        features["rounding_rate_mean"],
    ]

    if features["likert_columns_tested"] > 0:
        available_scores.extend([
            features["grim_fail_rate"],
            features["sprite_fail_rate"],
        ])

    screening_score = float(
        np.clip(np.mean(available_scores), 0, 1)
    )

    return {
        "rows_analysed": len(numeric_df),
        "numeric_columns": len(numeric_df.columns),

        "grim_fail_rate": features["grim_fail_rate"],
        "sprite_fail_rate": features["sprite_fail_rate"],

        # Legacy dashboard fields retained for compatibility.
        # These are NOT predictions from the old trained models.
        "isolation_forest_score": 0.0,
        "xgboost_probability": 0.0,

        "final_score": round(screening_score, 4),

        "verdict": "STATISTICAL SCREENING ONLY — NOT A FABRICATION VERDICT",

        "model_status": "Trained classifier disabled: feature schema mismatch risk",

        "screening_note": (
            "The score summarizes basic statistical indicators. "
            "It is not a probability that the dataset is fabricated. "
            "GRIM and SPRITE checks apply only to eligible 1-5 integer data."
        ),

        "duplicate_row_rate": features["duplicate_row_rate"],
        "rounding_rate_mean": features["rounding_rate_mean"],
        "likert_columns_tested": features["likert_columns_tested"],
    }
