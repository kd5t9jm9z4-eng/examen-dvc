import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# Chemins des fichiers
DATA_DIR = Path("data/processed_data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des donnees d'entrainement
X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

# Chargement des meilleurs hyperparametres
best_params = joblib.load(MODEL_DIR / "best_params.pkl")

# Initialisation du modele optimise
model = RandomForestRegressor(
    **best_params,
    random_state=42,
    n_jobs=-1
)

# Entrainement du modele
model.fit(X_train, y_train)

# Sauvegarde du modele
joblib.dump(model, MODEL_DIR / "model.pkl")

# Affichage des resultats
print("Entrainement termine.")
print("Nombre d'observations :", X_train.shape[0])
print("Nombre de variables :", X_train.shape[1])
print("Hyperparametres :", best_params)
print("Nombre d'arbres :", len(model.estimators_))
print("Modele sauvegarde dans models/model.pkl")
