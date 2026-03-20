# M6 - Brief 2 - Test, feedback et réentraînement dynamique d'un modèle sur MNIST

Application complète de test d'un modèle MNIST en conditions proches de la production:

- **Streamlit** pour dessiner un chiffre et envoyer l'image à l'API
- **FastAPI** pour la prédiction et la correction
- **SQLite** pour stocker les feedbacks utilisateurs
- **Prefect** pour analyser les erreurs et déclencher le réentraînement
- **Optuna** pour optimiser automatiquement les hyperparamètres
- **MLflow** pour tracer les métriques et comparer les versions de modèles
- **Docker / Docker Compose** pour l'exécution locale
- **GitHub Actions** pour CI basique

## Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> S[Streamlit Canvas]
    S -->|PNG 28x28| A[FastAPI /predict]
    A --> M[Modèle CNN]
    M --> A
    A --> S
    S -->|Correction| C[FastAPI /correct]
    C --> DB[(SQLite)]
    DB --> P[Prefect Flow]
    P --> D[Analyse des erreurs / drift]
    D -->|seuil dépassé| T[Réentraînement]
    T --> O[Optuna]
    O --> N[Nouveau modèle versionné]
    N --> A
    T --> ML[MLflow]
```

## Arborescence

```text
mnist_feedback_app/
├── app/
│   ├── api/
│   │   └── main.py
│   ├── core/
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── db.py
│   │   ├── drift.py
│   │   ├── mlflow_utils.py
│   │   ├── model.py
│   │   ├── schemas.py
│   │   └── storage.py
│   ├── pipelines/
│   │   ├── prefect_flow.py
│   │   └── retrain.py
│   ├── streamlit/
│   │   └── app.py
│   ├── data/
│   └── models/
├── tests/
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.streamlit
├── requirements.txt
└── prefect.yaml
```

## Fonctionnalités couvertes

### 1) Interface utilisateur
- dessin libre avec `streamlit-drawable-canvas`
- prévisualisation 28x28
- bouton de prédiction
- correction manuelle de 0 à 9
- affichage du statut du feedback

### 2) API
- `POST /predict` : reçoit un PNG, prétraite, prédit, retourne classe + confiance
- `POST /correct` : stocke l'image, la prédiction, la vraie classe, les métadonnées
- `GET /health` : endpoint de santé
- `GET /metrics/summary` : résumé des performances et des erreurs par classe

### 3) Stockage
- base SQLite `feedback.db`
- table `feedback_samples`
- image sauvegardée dans `app/data/raw_feedback/`
- traçabilité: date, prédiction, correction, confiance, source, hash, statut d'intégration

### 4) Analyse et dérive
- calcul du taux d'erreur global
- calcul du taux d'erreur par classe
- détection simple de drift par comparaison distribution des classes feedback vs baseline MNIST
- seuil de déclenchement configurable

### 5) Réentraînement
- charge MNIST historique
- fusionne les corrections validées
- applique nettoyage / validation
- Optuna optimise `learning_rate`, `dropout`, `batch_size`
- enregistre métriques et artefacts dans MLflow
- sauvegarde `best_model.keras` + `model_metadata.json`

## Installation locale

### 1. Créer l'environnement

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Lancer l'entraînement initial

```bash
python -m app.pipelines.retrain --baseline-only
```

### 3. Lancer l'API

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Lancer Streamlit

```bash
streamlit run app/streamlit/app.py
```

### 5. Lancer MLflow

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

### 6. Lancer Prefect

Une méthode simple consiste à utiliser `flow.serve(...)` avec une planification par intervalle. La documentation Prefect v3 indique qu'un déploiement peut être créé via `serve` et programmé avec des paramètres comme `interval`, `cron` ou `rrule`. citeturn694476search0turn694476search3turn694476search9turn694476search12

```bash
python -m app.pipelines.prefect_flow
```

## Lancement via Docker Compose

```bash
docker compose up --build
```

Services inclus:
- `api`
- `streamlit`
- `mlflow`

## Variables d'environnement

Voir `.env.example`.

Variables principales:
- `MODEL_PATH`
- `DATABASE_URL`
- `MLFLOW_TRACKING_URI`
- `ERROR_RATE_THRESHOLD`
- `CLASS_FAILURE_THRESHOLD`
- `PREFECT_ANALYSIS_INTERVAL_SECONDS`

## Détection de drift

Le projet embarque une détection simple mais exploitable:
- **data drift**: divergence entre la distribution des classes corrigées et une distribution de référence
- **concept drift**: hausse du taux d'erreur global ou par classe
- **alerte**: si le seuil est dépassé, le flow Prefect déclenche le réentraînement

## Optuna

Optuna fournit une API `create_study()` pour créer une étude d'optimisation et un style "define-by-run" pour proposer les hyperparamètres avec des méthodes comme `suggest_float`. citeturn694476search2turn694476search5turn694476search8turn694476search14

## Streamlit canvas

Le composant `streamlit-drawable-canvas` permet d'offrir une surface de dessin dans Streamlit, mais son dépôt public est actuellement indiqué comme non maintenu. Le projet fourni ici l'utilise quand même car il correspond exactement au besoin pédagogique du brief. citeturn694476search1turn694476search13

## Déclenchement automatique du cycle d'amélioration

Le flow Prefect analyse périodiquement les nouvelles corrections. Si l'une des conditions suivantes est vraie:
- taux d'erreur global > `ERROR_RATE_THRESHOLD`
- nombre d'échecs pour une classe > `CLASS_FAILURE_THRESHOLD`
- drift de distribution > `DRIFT_THRESHOLD`

alors le réentraînement est déclenché.

## Avant / après réentraînement

Les comparaisons sont historisées dans MLflow:
- accuracy validation
- loss validation
- taille du dataset enrichi
- hyperparamètres retenus
- version du modèle
