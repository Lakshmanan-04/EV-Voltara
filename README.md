# Voltara — EV Battery Health & Vehicle Management

## Run locally (Windows PowerShell)

Open PowerShell in this folder, then run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install flask pandas scikit-learn joblib matplotlib
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in your browser. Keep the terminal open while using the app.

## Model and evaluation

The training script uses a stratified 80/20 holdout split. Hyperparameters are selected with 5-fold cross-validation on the training portion only. It saves:

- `model/battery_health_model.pkl`
- `model/scaler.pkl`
- `model/evaluation_metrics.json`
- `static/confusion_matrix.png`

The supplied CSV appears to contain one ordered battery trajectory (healthy rows followed by degraded rows). Random train/test splitting can overestimate generalization when adjacent measurements are correlated. Treat the reported metrics as exploratory until the model is validated on separate battery runs or independently collected data. Do not present the score as real-world accuracy without that validation.

## Interface

The frontend is a responsive dark, glass-inspired interface with a CSS 3D battery animation, subtle motion, and reduced-motion accessibility support. No frontend build step is required.

## Reproduced benchmark from the included dataset

Using the included 728-row cleaned dataset, a scaled KNN classifier with 7 neighbours, distance weighting and Euclidean distance produced **93.15%** on the stratified 20% holdout (146 rows), and **90.37%** nested 5-fold CV accuracy on the training portion. Holdout ROC-AUC was **0.9822**. See `model/evaluation_metrics.json` and `static/confusion_matrix.png`.

These are random-split results on this supplied dataset, not a guarantee of exactly 90.09% and not a substitute for testing on independent battery cycles. The dataset has one class transition in row order, which is a warning that adjacent rows may be correlated. Collect separate battery runs / cell IDs and evaluate with a group- or time-aware split for a defensible real-world estimate.
