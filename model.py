
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, r2_score


FEATURES = [
    "attendance",
    "internal_marks",
    "assignment",
    "study_hours",
    "previous_gpa"
]

TARGET = "final_score"


def generate_sample_data(rows=600):
    """Generate demonstration data when no CSV is uploaded."""

    rng = np.random.default_rng(42)

    data = pd.DataFrame({
        "attendance": rng.integers(40, 101, rows),
        "internal_marks": rng.integers(10, 101, rows),
        "assignment": rng.integers(0, 101, rows),
        "study_hours": rng.integers(1, 11, rows),
        "previous_gpa": rng.uniform(4, 10, rows)
    })

    score = (
        data["attendance"] * 0.20
        + data["internal_marks"] * 0.30
        + data["assignment"] * 0.15
        + data["study_hours"] * 2
        + data["previous_gpa"] * 2
    )

    data[TARGET] = np.clip(
        score + rng.normal(0, 4, rows),
        0,
        100
    )

    return data


def validate_data(data):
    """Check whether the uploaded dataset has the required columns."""

    required = FEATURES + [TARGET]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    data = data[required].copy()

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()

    if len(data) < 30:
        raise ValueError(
            "At least 30 valid student records are required."
        )

    if not data[required].apply(
        lambda col: np.isfinite(col).all()
    ).all():
        raise ValueError("Dataset contains invalid numerical values.")

    if not data["attendance"].between(0, 100).all():
        raise ValueError("Attendance must be between 0 and 100.")

    if not data["internal_marks"].between(0, 100).all():
        raise ValueError("Internal marks must be between 0 and 100.")

    if not data["assignment"].between(0, 100).all():
        raise ValueError("Assignment must be between 0 and 100.")

    if not data["study_hours"].between(0, 24).all():
        raise ValueError("Study hours must be between 0 and 24.")

    if not data["previous_gpa"].between(0, 10).all():
        raise ValueError("Previous GPA must be between 0 and 10.")

    if not data[TARGET].between(0, 100).all():
        raise ValueError("Final score must be between 0 and 100.")

    return data.reset_index(drop=True)


def train_models(data):
    """Train and compare three regression models."""

    data = validate_data(data)

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    algorithms = {
        "Random Forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=120,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    trained_models = {}
    results = []

    for name, algorithm in algorithms.items():

        algorithm.fit(X_train, y_train)

        predictions = algorithm.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        trained_models[name] = algorithm

        results.append({
            "Model": name,
            "MAE": round(mae, 3),
            "R2 Score": round(r2, 3)
        })

    results_df = pd.DataFrame(results).sort_values(
        "MAE",
        ascending=True
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    return {
        "models": trained_models,
        "best_model": best_model,
        "best_name": best_name,
        "results": results_df,
        "data": data,
        "test_rows": len(X_test)
    }


def predict_risk(score):
    """Classify estimated academic performance."""

    if score < 50:
        return "High Risk"

    elif score < 70:
        return "Medium Risk"

    return "Low Risk"
