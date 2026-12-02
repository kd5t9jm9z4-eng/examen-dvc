import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Chemins des fichiers
DATA_DIR = Path("data/processed_data")
MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")

METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des donnees de test
X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

# Chargement du modele entraine
model = joblib.load(MODEL_DIR / "model.pkl")

# Generation des predictions
y_pred = model.predict(X_test)

# Calcul des metriques
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Dictionnaire des scores
scores = {
    "MSE": float(mse),
    "RMSE": float(rmse),
    "MAE": float(mae),
    "R2": float(r2)
}

# Sauvegarde des metriques
with open(METRICS_DIR / "scores.json", "w") as f:
    json.dump(scores, f, indent=4)

# Construction du dataset de predictions
predictions = pd.DataFrame({
    "y_true": y_test.to_numpy(),
    "y_pred": y_pred,
    "residual": y_test.to_numpy() - y_pred
})

# Sauvegarde des predictions
predictions.to_csv(
    "data/predictions.csv",
    index=False
)

# Affichage des performances
print("Evaluation terminee.")
print("Nombre de predictions :", len(y_pred))
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"R2   : {r2:.6f}")

print("\nApercu des predictions :")
print(predictions.head(10))

print("\nFichiers sauvegardes :")
print("data/predictions.csv")
print("metrics/scores.json")
