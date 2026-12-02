import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# Chemins des fichiers
DATA_DIR = Path("data/processed_data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des donnees d'entrainement
X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

# Initialisation du modele
model = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

# Grille des hyperparametres
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# Validation croisee temporelle
cv = TimeSeriesSplit(n_splits=5)

# Recherche des meilleurs hyperparametres
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

# Entrainement
grid_search.fit(X_train, y_train)

# Recuperation des meilleurs parametres
best_params = grid_search.best_params_

# Sauvegarde des meilleurs parametres
joblib.dump(
    best_params,
    MODEL_DIR / "best_params.pkl"
)

# Affichage des resultats
print("\nGridSearch termine.")
print("Meilleurs hyperparametres :", best_params)
print("Meilleur MSE CV :", -grid_search.best_score_)
print("Meilleur RMSE CV :", (-grid_search.best_score_) ** 0.5)
