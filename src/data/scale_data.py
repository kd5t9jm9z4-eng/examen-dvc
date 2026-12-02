import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Chemins des fichiers
DATA_DIR = Path("data/processed_data")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des donnees
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

# Initialisation du scaler
scaler = StandardScaler()

# Standardisation des donnees
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Conversion en DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# Sauvegarde des datasets standardises
X_train_scaled.to_csv(
    DATA_DIR / "X_train_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    DATA_DIR / "X_test_scaled.csv",
    index=False
)

# Sauvegarde du scaler
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

# Verification des resultats
print("Standardisation terminee.")
print("X_train_scaled :", X_train_scaled.shape)
print("X_test_scaled  :", X_test_scaled.shape)

print("\nMoyennes du train :")
print(X_train_scaled.mean().round(6))

print("\nEcarts-types du train :")
print(X_train_scaled.std(ddof=0).round(6))
