"""Train and evaluate the EV battery health classifier.

The test set is held out before hyperparameter tuning. The current dataset appears
trajectory-ordered, so random-split metrics should be treated as an exploratory
benchmark rather than independent real-world validation.
"""
from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
STATIC_DIR = ROOT / "static"
MODEL_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

# Load and validate the supplied dataset.
df = pd.read_csv(ROOT / "EVBattery_Dataset.csv")
required = ["SOC", "Temperature", "Voltage", "Label"]
missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

df = df[required].apply(pd.to_numeric, errors="coerce").dropna()
df = df[df["Label"].isin([0, 1])].copy()
if df.empty or df["Label"].nunique() != 2:
    raise ValueError("The cleaned dataset must contain examples of both labels 0 and 1.")

X = df[["SOC", "Temperature", "Voltage"]]
y = df["Label"].astype(int)

# Stratified holdout; the test set is not used for parameter selection.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {
    "n_neighbors": list(range(3, 22, 2)),
    "weights": ["uniform", "distance"],
    "p": [1, 2],
}
search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    refit=True,
)
search.fit(X_train_scaled, y_train)
model = search.best_estimator_

pred = model.predict(X_test_scaled)
prob = model.predict_proba(X_test_scaled)[:, 1]
accuracy = accuracy_score(y_test, pred)
roc_auc = roc_auc_score(y_test, prob)
inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=17)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nested_search = GridSearchCV(
    KNeighborsClassifier(), param_grid=param_grid, cv=inner_cv,
    scoring="accuracy", n_jobs=1
)
nested_scores = cross_val_score(
    nested_search, X_train_scaled, y_train, cv=outer_cv,
    scoring="accuracy", n_jobs=1
)

print(f"Cleaned dataset: {len(df)} rows")
print(f"Class counts: {y.value_counts().sort_index().to_dict()}")
print(f"Best parameters: {search.best_params_}")
print(f"Nested 5-fold CV accuracy: {nested_scores.mean():.4%} +/- {nested_scores.std():.4%}")
print(f"Holdout accuracy: {accuracy:.4%}")
print(f"Holdout ROC-AUC: {roc_auc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, pred, target_names=["Good / Healthy", "Bad / Degraded"], digits=4))

# Persist model, scaler, and transparent evaluation metadata.
joblib.dump(model, MODEL_DIR / "battery_health_model.pkl")
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
metrics = {
    "model": "K-Nearest Neighbors",
    "dataset_rows_after_cleaning": int(len(df)),
    "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
    "test_size": 0.2,
    "random_state": 42,
    "stratified_split": True,
    "best_parameters": search.best_params_,
    "nested_cv_accuracy_mean": float(nested_scores.mean()),
    "nested_cv_accuracy_std": float(nested_scores.std()),
    "holdout_accuracy": float(accuracy),
    "holdout_roc_auc": float(roc_auc),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "note": "Exploratory random split. Dataset rows appear trajectory-ordered; validate on independent battery runs before claiming real-world generalization."
}
(MODEL_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(5.2, 4.2))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Good", "Degraded"], cmap="Greens", ax=ax, colorbar=False
)
ax.set_title("Battery health · holdout results")
fig.tight_layout()
fig.savefig(STATIC_DIR / "confusion_matrix.png", dpi=180, transparent=True)
plt.close(fig)
print("\nSaved model, scaler, evaluation metrics, and confusion matrix.")
