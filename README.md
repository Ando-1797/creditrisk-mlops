
# CreditRisk MLOps

## Présentation du projet

**CreditRisk MLOps** est un projet académique de Master 1 consacré à la conception et à la réalisation d'une plateforme MLOps de prédiction du risque de défaut de paiement.

L'objectif est de construire un pipeline complet de Machine Learning intégrant la préparation des données, l'entraînement, le suivi des expériences, l'exposition du modèle via une API REST et l'automatisation des tests.

## Objectifs

- Télécharger et préparer un jeu de données de crédit.
- Explorer les données et produire des analyses statistiques.
- Entraîner et comparer plusieurs algorithmes de classification.
- Suivre les expériences et gérer les modèles avec MLflow.
- Exposer les prédictions avec FastAPI.
- Automatiser les tests avec Pytest et GitHub Actions.
- Préparer la conteneurisation et le déploiement avec Docker et Kubernetes.
- Étudier la surveillance des modèles et la détection de dérive.

## Technologies utilisées

| Domaine | Technologies |
|---|---|
| Langage | Python 3.12 |
| Data Science | Pandas, NumPy, Scikit-learn |
| Dataset | UCI German Credit |
| Tracking ML | MLflow |
| API REST | FastAPI, Uvicorn |
| Validation | Pydantic |
| Tests | Pytest, HTTPX |
| CI | GitHub Actions |
| Système | Ubuntu Linux |

## Architecture du projet

```text
creditrisk-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
├── mlartifacts/
├── reports/
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   ├── data/
│   │   ├── download_data.py
│   │   └── eda.py
│   └── models/
│       └── train.py
├── tests/
│   ├── conftest.py
│   └── test_api.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Installation

Cloner le dépôt :

```bash
git clone <URL_DU_DEPOT>
cd creditrisk-mlops
```

Créer et activer l'environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements-dev.txt
```

## Pipeline Machine Learning

### 1. Téléchargement des données

```bash
python -m src.data.download_data
```

### 2. Analyse exploratoire

```bash
python -m src.data.eda
```

### 3. Entraînement des modèles

Démarrer d'abord le serveur MLflow :

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

Dans un autre terminal, lancer :

```bash
cd ~/Projects/creditrisk-mlops
source .venv/bin/activate
python -m src.models.train
```

Interface MLflow :

http://127.0.0.1:5000

## API de prédiction

Démarrer l'API avec MLflow actif :

```bash
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

Documentation interactive :

http://127.0.0.1:8000/docs

Endpoints principaux :

- `GET /` : accueil de l'API.
- `GET /health` : état de santé.
- `POST /predict` : prédiction du risque de crédit.

## Tests automatisés

Exécuter les tests :

```bash
pytest -v
```

Les tests vérifient les endpoints, les prédictions et la validation des entrées.

## Intégration continue

GitHub Actions exécute automatiquement les tests lors d'un `push` ou d'une `pull_request` sur la branche `master`.

Workflow :

`.github/workflows/ci.yml`

## Évaluation du modèle

Le projet compare notamment la régression logistique et le Random Forest.

Les métriques étudiées comprennent :

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Coût métier des erreurs de classification

Le coût métier distingue les faux négatifs et les faux positifs afin de tenir compte des conséquences d'une mauvaise décision de crédit.

## Limites

Ce projet utilise le dataset historique UCI German Credit, composé de 1 000 observations.

Il s'agit d'un prototype académique. Il ne doit pas être utilisé directement pour prendre de véritables décisions d'octroi de crédit sans validation supplémentaire, analyse de l'équité, données représentatives et conformité réglementaire.

## Auteur

**Ando-1797**

Projet académique — Master 1  
CreditRisk MLOps
