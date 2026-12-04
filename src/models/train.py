
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. CONFIGURATION GENERALE
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# Configuration MLflow
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_NAME = "CreditRisk_Experiments"

# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/processed/credit_risk.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


# ============================================================
# 2. COUT METIER DES ERREURS
# ============================================================

# 0 = Good risk
# 1 = Bad risk

COST_BAD_PREDICTED_GOOD = 5
COST_GOOD_PREDICTED_BAD = 1


def calculate_credit_cost(y_true, y_pred):
    """
    Calcule le coût métier des erreurs de prédiction.

    Une mauvaise prédiction Good pour un client Bad
    coûte 5.

    Une mauvaise prédiction Bad pour un client Good
    coûte 1.
    """

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    false_bad = matrix[0, 1]
    false_good = matrix[1, 0]

    total_cost = (
        false_bad * COST_GOOD_PREDICTED_BAD
        + false_good * COST_BAD_PREDICTED_GOOD
    )

    return total_cost


def credit_cost_scorer(estimator, X, y):
    """
    Scorer compatible avec scikit-learn.

    Scikit-learn cherche à maximiser les scores.
    Nous retournons donc le coût avec un signe négatif.
    """

    predictions = estimator.predict(X)

    return -calculate_credit_cost(y, predictions) / len(y)


# ============================================================
# 3. PRETRAITEMENT DES DONNEES
# ============================================================

def build_preprocessor(X):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Traitement des variables numériques
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    # Traitement des variables catégorielles
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_columns,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ),
    ])

    return preprocessor


# ============================================================
# 4. CONSTRUCTION DES MODELES
# ============================================================

def build_models(preprocessor):

    # Logistic Regression
    logistic_regression = Pipeline([
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    # Random Forest
    random_forest = Pipeline([
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])

    return {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
    }


# ============================================================
# 5. RECUPERATION DES PARAMETRES
# ============================================================

def get_classifier_params(model):
    """
    Récupère les paramètres du classificateur
    pour les enregistrer dans MLflow.
    """

    classifier = model.named_steps["classifier"]

    params = classifier.get_params()

    return {
        key: value
        for key, value in params.items()
        if isinstance(value, (str, int, float, bool))
    }


# ============================================================
# 6. FONCTION PRINCIPALE
# ============================================================

def main():

    print("=" * 60)
    print("CREDIT RISK MLOPS - MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # Connexion à MLflow
    # --------------------------------------------------------

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )

    print("\nConnexion MLflow réussie.")
    print(f"Tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"Expérience : {MLFLOW_EXPERIMENT_NAME}")

    # --------------------------------------------------------
    # Chargement du dataset
    # --------------------------------------------------------

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "credit_risk" not in df.columns:

        raise ValueError(
            "La colonne credit_risk est absente."
        )

    X = df.drop(
        columns=["credit_risk"]
    )

    y = df["credit_risk"]

    print(f"\nDataset : {df.shape}")
    print(f"Observations : {len(df)}")
    print(f"Variables : {X.shape[1]}")

    print("\nRépartition des classes :")
    print(y.value_counts().sort_index())

    # --------------------------------------------------------
    # Séparation des données
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\nSéparation des données :")
    print(f"Entraînement : {len(X_train)}")
    print(f"Test : {len(X_test)}")

    # --------------------------------------------------------
    # Construction des modèles
    # --------------------------------------------------------

    preprocessor = build_preprocessor(X_train)

    models = build_models(preprocessor)

    # --------------------------------------------------------
    # Validation croisée
    # --------------------------------------------------------

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "credit_cost": credit_cost_scorer,
    }

    results_by_model = {}

    best_model_name = None

    best_cost = float("inf")

    print("\nÉvaluation par validation croisée...")

    # --------------------------------------------------------
    # Un Run MLflow pour chaque modèle
    # --------------------------------------------------------

    for name, model in models.items():

        print("\n" + "-" * 50)
        print(f"Modèle : {name}")
        print("-" * 50)

        with mlflow.start_run(run_name=name):

            # Enregistrement des paramètres
            mlflow.log_params({
                "model_name": name,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "cv_folds": N_SPLITS,
                "number_of_features": X.shape[1],
                "training_observations": len(X_train),
            })

            mlflow.log_params(
                get_classifier_params(model)
            )

            # Exécution de la validation croisée
            results = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=False,
            )

            # Calcul des moyennes
            mean_cost = -results[
                "test_credit_cost"
            ].mean()

            mean_auc = results[
                "test_roc_auc"
            ].mean()

            mean_f1 = results[
                "test_f1"
            ].mean()

            # Enregistrement des métriques dans MLflow
            mlflow.log_metrics({
                "cv_mean_cost": float(mean_cost),
                "cv_mean_roc_auc": float(mean_auc),
                "cv_mean_f1": float(mean_f1),
            })

            # Conservation des résultats
            results_by_model[name] = {
                "cv_mean_cost": float(mean_cost),
                "cv_mean_roc_auc": float(mean_auc),
                "cv_mean_f1": float(mean_f1),
            }

            print(
                f"Coût moyen : {mean_cost:.4f}"
            )

            print(
                f"ROC-AUC moyen : {mean_auc:.4f}"
            )

            print(
                f"F1 moyen : {mean_f1:.4f}"
            )

            # Sélection selon le coût métier
            if mean_cost < best_cost:

                best_cost = mean_cost

                best_model_name = name

    # --------------------------------------------------------
    # Sélection du meilleur modèle
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print(
        f"Meilleur modèle : {best_model_name}"
    )

    print("=" * 60)

    best_model = models[best_model_name]

    # --------------------------------------------------------
    # Entraînement final
    # --------------------------------------------------------

    best_model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Prédictions sur les données de test
    # --------------------------------------------------------

    y_pred = best_model.predict(X_test)

    if hasattr(best_model, "predict_proba"):

        y_proba = best_model.predict_proba(X_test)[:, 1]

        test_auc = roc_auc_score(
            y_test,
            y_proba,
        )

    else:

        test_auc = None

    # --------------------------------------------------------
    # Matrice de confusion
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    )

    # --------------------------------------------------------
    # Calcul des métriques finales
    # --------------------------------------------------------

    metrics = {

        "selected_model": best_model_name,

        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),

        "precision_bad": float(
            precision_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),

        "recall_bad": float(
            recall_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),

        "f1_bad": float(
            f1_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),

        "roc_auc": (
            float(test_auc)
            if test_auc is not None
            else None
        ),

        "credit_cost": int(
            calculate_credit_cost(y_test, y_pred)
        ),

        "confusion_matrix": matrix.tolist(),

        "cross_validation": results_by_model,
    }

    # --------------------------------------------------------
    # Affichage des résultats
    # --------------------------------------------------------

    print("\nMatrice de confusion :")

    print(matrix)

    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "Good risk",
                "Bad risk",
            ],
            zero_division=0,
        )
    )

    print("\nMétriques finales :")

    for key, value in metrics.items():

        if key != "cross_validation":

            print(f"{key}: {value}")

    # --------------------------------------------------------
    # Sauvegarde locale
    # --------------------------------------------------------

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        best_model,
        ARTIFACTS_DIR / "model.pkl",
    )

    with open(
        ARTIFACTS_DIR / "metrics.json",
        "w",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Run final MLflow
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name="best-model-final-evaluation"
    ):

        # Enregistrement des paramètres
        mlflow.log_params({

            "selected_model": best_model_name,

            "random_state": RANDOM_STATE,

            "test_size": TEST_SIZE,

            "cv_folds": N_SPLITS,

            "training_observations": len(X_train),

            "test_observations": len(X_test),

            "number_of_features": X.shape[1],
        })

        # Enregistrement des métriques numériques
        test_metrics = {

            key: value

            for key, value in metrics.items()

            if isinstance(value, (int, float))
            and value is not None
        }

        mlflow.log_metrics(test_metrics)

        # Enregistrement du fichier JSON
        mlflow.log_dict(
            metrics,
            "metrics.json",
        )

        # Enregistrement du modèle dans MLflow
        mlflow.sklearn.log_model(

            sk_model=best_model,

            name="credit-risk-model",

            input_example=X_train.head(5),

            # Types explicitement autorisés pour
            # notre modèle Random Forest créé localement.
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        print(
            "\nModèle et métriques enregistrés dans MLflow."
        )

    # --------------------------------------------------------
    # Résumé final
    # --------------------------------------------------------

    print("\nFichiers générés :")

    print(
        ARTIFACTS_DIR / "model.pkl"
    )

    print(
        ARTIFACTS_DIR / "metrics.json"
    )

    print("\nEntraînement terminé avec succès !")


# ============================================================
# 7. EXECUTION DU PROGRAMME
# ============================================================

if __name__ == "__main__":

    main()
