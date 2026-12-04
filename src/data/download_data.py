
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

RAW_FILE = RAW_DIR / "german_credit.csv"
PROCESSED_FILE = PROCESSED_DIR / "credit_risk.csv"

DATASET_ID = 144

# Correspondance des variables UCI
COLUMN_MAPPING = {
    "Attribute1": "checking_account",
    "Attribute2": "duration",
    "Attribute3": "credit_history",
    "Attribute4": "purpose",
    "Attribute5": "credit_amount",
    "Attribute6": "savings",
    "Attribute7": "employment",
    "Attribute8": "installment_rate",
    "Attribute9": "personal_status",
    "Attribute10": "other_debtors",
    "Attribute11": "residence_since",
    "Attribute12": "property",
    "Attribute13": "age",
    "Attribute14": "other_installment_plans",
    "Attribute15": "housing",
    "Attribute16": "existing_credits",
    "Attribute17": "job",
    "Attribute18": "dependents",
    "Attribute19": "telephone",
    "Attribute20": "foreign_worker",
}


def download_dataset():
    """Télécharge et prépare le dataset German Credit."""

    print("=" * 60)
    print("CREDITRISK MLOPS - DATASET DOWNLOAD")
    print("=" * 60)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Connexion à la plateforme UCI...")

    dataset = fetch_ucirepo(id=DATASET_ID)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    print("[2/5] Vérification des données...")

    print(f"Nombre d'observations : {len(X)}")
    print(f"Nombre de variables : {len(X.columns)}")
    print(f"Colonnes reçues : {list(X.columns)}")

    # Vérification des colonnes attendues
    expected_columns = list(COLUMN_MAPPING.keys())

    if set(X.columns) != set(expected_columns):
        raise ValueError(
            "Les colonnes retournées par UCI ne correspondent "
            "pas aux 20 attributs attendus. Vérifier les noms "
            "avant de poursuivre."
        )

    if len(y.columns) != 1:
        raise ValueError("Une seule colonne cible est attendue.")

    print("[3/5] Sauvegarde des données brutes...")

    raw_data = X.copy()
    raw_data["original_target"] = y.iloc[:, 0].values
    raw_data.to_csv(RAW_FILE, index=False)

    print("[4/5] Préparation des données...")

    X = X.rename(columns=COLUMN_MAPPING)

    target = pd.to_numeric(
        y.iloc[:, 0], errors="coerce"
    )

    target = target.map({
        1: 0,  # Good credit risk
        2: 1,  # Bad credit risk
    })

    if target.isna().any():
        raise ValueError("Valeurs de cible inconnues détectées.")

    X["credit_risk"] = target.astype(int).values

    if X.isnull().any().any():
        print("Attention : des valeurs manquantes sont présentes.")

    print("[5/5] Sauvegarde des données préparées...")

    X.to_csv(PROCESSED_FILE, index=False)

    print("\n" + "=" * 60)
    print("TÉLÉCHARGEMENT TERMINÉ")
    print("=" * 60)

    print(f"\nDimensions finales : {X.shape}")

    print("\nRépartition des classes :")
    print(
        X["credit_risk"]
        .value_counts()
        .rename(index={0: "Good risk", 1: "Bad risk"})
    )

    print("\nValeurs manquantes :")
    print(X.isnull().sum().sum())

    print(f"\nDataset brut : {RAW_FILE}")
    print(f"Dataset préparé : {PROCESSED_FILE}")


if __name__ == "__main__":
    download_dataset()
