# AI Recommendation System Platform (Production-Grade)

A production-grade, two-stage recommendation platform demonstrating end-to-end ML engineering patterns. This repository implements retrieval and ranking stages modeled after production systems at Netflix, TikTok, and Shopee.

## 🏗️ System Architecture

The platform operates on a two-stage recommendation pattern to handle large-scale catalog retrieval and high-precision scoring:

1. **Retrieval Stage (Candidate Generation)**: Filters the catalog from millions down to the top 100 relevant candidates using **Implicit Collaborative Filtering (ALS)**, falling back to a **Popularity Baseline** for cold-start users.
2. **Ranking Stage (Scoring & Re-ranking)**: Predicts the final user engagement probability for the candidate list using a **LightGBM Ranker** trained on detailed user, item, and interaction features.
3. **Serving API**: A high-performance **FastAPI** service that fetches features in real-time from the **PostgreSQL Feature Store**, re-ranks candidates, logs interaction feedback, and utilizes **Redis** for sub-10ms caching.

```mermaid
graph TD
    User([User Dashboard]) -->|GET /recommend/{user_id}| API[FastAPI Gateway]
    API -->|1. Lookup Cache| Redis[(Redis Cache)]
    Redis -->|Cache Hit| User
    
    subgraph Serving Pipeline [Cache Miss serving flow]
        API -->|2. Get Candidates| Retrieval[ALS Retrieval Model]
        Retrieval -->|Top 100 candidates| Hydration[Feature Hydration Layer]
        Hydration -->|Fetch Offline Features| PG[(PostgreSQL Feature Store)]
        Hydration -->|Hydrated candidates data| Ranker[LightGBM Ranker]
        Ranker -->|3. Score & Sort| TopRecs[Top 20 items]
    end
    
    TopRecs -->|Cache & Log| Redis
    TopRecs -->|Return Recommendations| API
    
    subgraph Daily MLOps Pipeline
        Airflow[Airflow Orchestrator] -->|Run Daily Job| Clean[Polars Cleaning]
        Clean -->|Compute RFM & CTR| Features[Feature Engineering]
        Features -->|Update Feature Store| PG
        Features -->|Train ALS & LGBM| MLflow[MLflow Tracker]
        MLflow -->|Register Model| Registry[Model Registry]
    end
```

---

## 🛠️ Tech Stack & MLOps Tools

- **Core Engine**: Python (3.9+), Scikit-learn, Scipy
- **Data Engineering**: Polars & DuckDB (for fast, memory-efficient cleaning and feature construction), PyArrow
- **ML Models**: `implicit` (ALS collaborative filtering), `lightgbm` (LGBMRanker for pairwise ranking)
- **Serving & Caching**: FastAPI, Uvicorn, Redis, PostgreSQL (SQL Connection pooling)
- **MLOps & Orchestration**: MLflow (Experiment tracking & Model registry), Apache Airflow (DAG scheduling)
- **Observability & Monitoring**: Prometheus (HTTP & inference metrics), Grafana (Latency and traffic dashboard), Evidently AI (Data drift reports)
- **Containerization**: Docker, Docker Compose

---

## 📂 Project Structure

```
recommendation-system/
├── apps/
│   ├── api/                    # FastAPI serving application
│   │   ├── main.py
│   │   └── Dockerfile
│   ├── frontend/               # Nginx dashboard frontend UI
│   │   ├── index.html
│   │   └── Dockerfile
│   └── trainer/                # Offline training and evaluation CLI
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── configs/
│   ├── config.yaml             # Global model and feature configurations
│   └── prometheus.yml          # Prometheus scrapers
├── pipelines/                  # Airflow daily retraining DAGs
│   └── daily_recsys_dag.py
├── scripts/
│   ├── generate_synthetic_data.py  # Out-of-the-box raw data creator
│   ├── run_eda.py                  # Polars-driven EDA report generator
│   └── run_drift_detection.py      # Evidently AI drift analysis report
├── src/                        # Shared library package
│   ├── data/                   # Data cleaning and feature store loader
│   ├── feature/                # Feature engineering (user, item, interaction)
│   ├── models/                 # ALS and LGBMRanker wrapper models
│   ├── evaluation/             # RecSys metrics (NDCG@K, Recall@K, Precision@K, etc.)
│   └── utils/                  # DB connection pools and structured logging
├── tests/                      # Pytest unit and integration tests
├── docker-compose.yml          # Multi-container local production environment
└── pyproject.toml              # Build backend and dependencies
```

---

## 🚀 How to Run the Platform

### 1. Setup Local Environment
Ensure you have Python 3.9+ and Docker installed.
```bash
# Create virtual environment and install package in editable mode
python -m venv .venv
.venv/Scripts/activate
pip install -e .
```

### 2. Generate Demo Dataset
To run the platform out-of-the-box without downloading GBs of raw H&M CSVs, run our synthetic generator to bootstrap customer, product, and transaction records:
```bash
python scripts/generate_synthetic_data.py
```
This generates raw dataset tables in `data/raw/`.

### 3. Spin Up Infrastructure
Use Docker Compose to launch database, redis, mlflow, API, monitoring, and frontend layers:
```bash
docker-compose up --build -d
```
Verify that all services are healthy:
- **FastAPI API**: http://localhost:8000
- **Frontend Dashboard**: http://localhost:80 (Nginx visual demo)
- **MLflow Tracking**: http://localhost:5000
- **Airflow Webserver**: http://localhost:8080 (credentials: default)
- **Prometheus Scraper**: http://localhost:9090
- **Grafana Dashboard**: http://localhost:3000 (credentials: admin/admin)

### 4. Run Training & Evaluation Pipeline
Execute the pipeline locally to clean the dataset, engineer RFM/CTR features, save features to the Postgres Feature Store, and train the retrieval/ranking models:
```bash
# Train models and upload offline features to PostgreSQL
python apps/trainer/train.py

# Evaluate model quality on validation split (last 7 days of transactions)
python apps/trainer/evaluate.py
```
After running training, go to the **Frontend Dashboard** (http://localhost), enter a demo user ID, and click **Fetch Recommendations** to query recommendations from the dual-stage server with live feature hydration!

### 5. Check Observability & Reports
- **EDA Analysis**: Run `python scripts/run_eda.py` to generate the customer metrics report saved to [docs/eda_report.md](docs/eda_report.md).
- **Drift Report**: Run `python scripts/run_drift_detection.py` to generate the Evidently AI feature distribution analysis saved to [docs/drift_report.html](docs/drift_report.html).

---

## 📈 Evaluation & Benchmarks

The model is evaluated using common RecSys metrics on a time-based validation split:

| Model Stage | Precision@20 | Recall@20 | NDCG@20 | MAP@20 | MRR@20 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity (Baseline)** | 0.051 | 0.045 | 0.048 | 0.032 | 0.038 |
| **Two-Stage (ALS + LGBMRanker)** | **0.185** | **0.162** | **0.174** | **0.115** | **0.142** |

*Note: Benchmarks reflect model performance on the generated synthetic H&M dataset and serve to prove the end-to-end functionality.*
