import json
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

DATA_PATH = Path("data/german_credit.csv")
SENSITIVE_COLS = ["personal_status", "foreign_worker"]

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
else:
    df = fetch_openml("credit-g", version=1, as_frame=True).frame
    df.to_csv(DATA_PATH, index=False)

y = (df["class"] == "bad").astype(int)
X = df.drop(columns=["class"] + SENSITIVE_COLS)

print(f"Rows: {len(df)} | Features kept: {X.shape[1]} | Bad credit: {y.sum()}")

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("prep", prep), ("clf", model)])

print(f"Train: {len(X_train)} | Test: {len(X_test)} | Num: {len(num_cols)} | Cat: {len(cat_cols)}")

candidates = {
    "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

for name, clf in candidates.items():
    scores = cross_val_score(make_pipeline(clf), X_train, y_train, cv=cv, scoring="roc_auc")
    cv_results[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
    print(f"CV {name}: ROC-AUC = {cv_results[name]['mean']} +/- {cv_results[name]['std']}")

best_name = max(cv_results, key=lambda k: cv_results[k]["mean"])
best_pipe = make_pipeline(candidates[best_name]).fit(X_train, y_train)
print(f"Selected model: {best_name}")

y_pred = best_pipe.predict(X_test)
y_prob = best_pipe.predict_proba(X_test)[:, 1]

test_metrics = {
    "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "f1": round(float(f1_score(y_test, y_pred)), 4),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
}

young = X_test["age"] < 25
older = X_test["age"] >= 25
rate_young = round(float((y_pred[young] == 0).mean()), 4)
rate_older = round(float((y_pred[older] == 0).mean()), 4)
fairness = {
    "age_under_25": {"count": int(young.sum()), "approval_rate": rate_young},
    "age_25_plus": {"count": int(older.sum()), "approval_rate": rate_older},
    "approval_rate_gap": round(abs(rate_older - rate_young), 4),
}

Path("artifacts").mkdir(exist_ok=True)
joblib.dump(best_pipe, "artifacts/model.joblib")
summary = {
    "selected_model": best_name,
    "excluded_sensitive_features": SENSITIVE_COLS,
    "cv_roc_auc": cv_results,
    "test_metrics": test_metrics,
    "fairness_by_age": fairness,
}
Path("artifacts/metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))