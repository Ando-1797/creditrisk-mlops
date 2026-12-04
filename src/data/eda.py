
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT_DIR / "data" / "processed" / "credit_risk.csv"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
REPORTS_DIR = ROOT_DIR / "reports"

TARGET = "credit_risk"

NUMERIC_FEATURES = [
    "duration",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "dependents",
]

CATEGORICAL_FEATURES = [
    "checking_account",
    "credit_history",
    "purpose",
    "savings",
    "employment",
]


def load_data():
    """Charge le dataset préparé."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_FILE}. "
            "Exécute d'abord download_data.py."
        )

    return pd.read_csv(DATA_FILE)


def analyze_data(df):
    """Affiche les informations statistiques."""

    print("\n" + "=" * 60)
    print("CREDITRISK MLOPS - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n[1] Dimensions du dataset")
    print(df.shape)

    print("\n[2] Types des variables")
    print(df.dtypes)

    print("\n[3] Valeurs manquantes")
    print(df.isnull().sum())

    print("\n[4] Statistiques descriptives")
    print(df.describe(include="all").T)

    print("\n[5] Répartition de la cible")
    print(df[TARGET].value_counts())

    print("\n[6] Pourcentage des classes")
    print(
        df[TARGET]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df.describe(include="all").T.to_csv(
        REPORTS_DIR / "descriptive_statistics.csv"
    )


def plot_class_distribution(df):
    """Visualise la répartition des risques."""

    plt.figure(figsize=(8, 5))

    ax = sns.countplot(
        data=df,
        x=TARGET,
        hue=TARGET,
        order=[0, 1],
        palette=["#2563EB", "#DC2626"],
        legend=False,
    )

    ax.set_title("Distribution du risque de crédit")
    ax.set_xlabel("Risque de crédit")
    ax.set_ylabel("Nombre d'observations")
    ax.set_xticks([0, 1], ["Good risk", "Bad risk"])

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "class_distribution.png",
        dpi=300
    )
    plt.close()


def plot_numeric_distributions(df):
    """Visualise les principales variables numériques."""

    for feature in NUMERIC_FEATURES:
        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=feature,
            hue=TARGET,
            bins=30,
            kde=True,
            element="step",
            stat="density",
            common_norm=False,
        )

        plt.title(f"Distribution de {feature}")
        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{feature}_distribution.png",
            dpi=300
        )
        plt.close()


def plot_categorical_distributions(df):
    """Visualise les principales variables catégorielles."""

    for feature in CATEGORICAL_FEATURES:
        plt.figure(figsize=(11, 6))

        sns.countplot(
            data=df,
            y=feature,
            hue=TARGET,
            palette=["#2563EB", "#DC2626"],
        )

        plt.title(f"Distribution de {feature} selon le risque")
        plt.xlabel("Nombre d'observations")
        plt.ylabel(feature)
        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{feature}_distribution.png",
            dpi=300
        )
        plt.close()


def plot_correlation_matrix(df):
    """Affiche les corrélations entre variables numériques."""

    numeric_df = df.select_dtypes(include="number")

    correlation = numeric_df.corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Matrice de corrélation")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "correlation_matrix.png",
        dpi=300
    )
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement des données...")
    df = load_data()

    analyze_data(df)

    print("\nGénération des graphiques...")

    plot_class_distribution(df)
    plot_numeric_distributions(df)
    plot_categorical_distributions(df)
    plot_correlation_matrix(df)

    print("\n" + "=" * 60)
    print("ANALYSE EXPLORATOIRE TERMINÉE")
    print("=" * 60)

    print(f"\nGraphiques enregistrés dans : {FIGURES_DIR}")
    print(f"Rapport statistique : {REPORTS_DIR}")


if __name__ == "__main__":
    main()
