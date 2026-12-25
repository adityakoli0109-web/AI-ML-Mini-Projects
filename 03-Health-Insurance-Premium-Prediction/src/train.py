from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "health_insurance_premium.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "annual_premium"

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")
    data = data.dropna(subset=[TARGET])
    X = data.drop(columns=[TARGET, "monthly_premium"], errors="ignore")
    y = data[TARGET]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=2,
            random_state=42
        )
    }

    results = []
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        metrics = {
            "model": name,
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": rmse,
            "R2": float(r2_score(y_test, predictions))
        }
        results.append(metrics)
        fitted[name] = pipeline
        print(f"{name}: MAE={metrics['MAE']:.2f}, RMSE={rmse:.2f}, R2={metrics['R2']:.4f}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    summary = {
        "best_model": best_name,
        "target": TARGET,
        "test_rows": int(len(X_test)),
        "features": X.columns.tolist(),
        "note": "Metrics are from a synthetic educational dataset."
    }
    (OUTPUT_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Feature importance for tree-based winning models
    model = best_pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        importances = model.feature_importances_
        top = pd.Series(importances, index=names).sort_values().tail(15)
        plt.figure(figsize=(9, 6))
        top.plot(kind="barh")
        plt.title(f"Top Feature Importances — {best_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
        plt.close()

    print(f"\nBest model: {best_name}")
    print(f"Saved model: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved metrics: {OUTPUT_DIR / 'model_metrics.csv'}")

if __name__ == "__main__":
    main()
