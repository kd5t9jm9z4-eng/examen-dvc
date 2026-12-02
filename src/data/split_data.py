import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Chemins des donnees
RAW_PATH = Path("data/raw_data/raw.csv")
OUTPUT_DIR = Path("data/processed_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des donnees
df = pd.read_csv(RAW_PATH)

# Tri chronologique
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Separation des variables explicatives et de la cible
X = df.drop(columns=["date", "silica_concentrate"])
y = df["silica_concentrate"]

# Separation train / test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# Sauvegarde des datasets
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

# Affichage des dimensions
print("Split des donnees termine.")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)
