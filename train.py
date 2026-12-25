import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

FEATURES = [
    "attendance_rate",
    "task_completion_rate",
    "avg_completion_days",
    "avg_feedback_rating",
]

df = pd.read_csv("interns.csv")
X, y = df[FEATURES], df["final_score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Baseline (mean)": DummyRegressor(),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        random_state=42,
    ),
}

# The imputer sits inside the pipeline so it only learns from training data
pipes = {
    name: make_pipeline(SimpleImputer(strategy="median"), m)
    for name, m in models.items()
}

# Choose the model using cross-validation on the training set only
cv_mae = {}
for name, pipe in pipes.items():
    scores = cross_val_score(
        pipe, X_train, y_train, cv=5, scoring="neg_mean_absolute_error"
    )
    cv_mae[name] = -scores.mean()
    print(f"{name:18s} CV MAE = {cv_mae[name]:.2f}")

best_name = min(cv_mae, key=cv_mae.get)
best = pipes[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
print(f"\nBest: {best_name}")
print(f"Test MAE  = {mean_absolute_error(y_test, pred):.2f}")
print(f"Test RMSE = {root_mean_squared_error(y_test, pred):.2f}")
print(f"Test R2   = {r2_score(y_test, pred):.3f}")


def category(score):
    return "Excel" if score >= 75 else "Struggle" if score < 55 else "On track"


actual_cat = y_test.map(category)
pred_cat = pd.Series(pred, index=y_test.index).map(category)
print("\nRows = actual, columns = predicted")
print(pd.crosstab(actual_cat, pred_cat))

imp = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=42)
pd.Series(imp.importances_mean, index=FEATURES).sort_values().plot.barh()
plt.title("Feature importance (permutation)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

plt.scatter(y_test, pred, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--")
plt.xlabel("Actual score")
plt.ylabel("Predicted score")
plt.title(best_name)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)

joblib.dump({"model": best, "features": FEATURES}, "model.joblib")
