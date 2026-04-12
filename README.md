---
title: E-Commerce Customer Intelligence System
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.32.0"
app_file: app.py
pinned: false
---

# E-Commerce Customer Intelligence System 🛍️

An end-to-end Machine Learning Operations (MLOps) and Customer Intelligence pipeline that extracts data from BigQuery, models customer segments and churn probabilities using Machine Learning, and visualizes insights on a responsive Streamlit dashboard.

---

## 🏗️ Architecture

![Architecture Diagram](docs/architecture.png)

This system is built using a decoupled architecture approach. The pipeline follows these logical layers:

1. **Data Engineering (ETL)**:
   - **Extract**: Retrieves raw datasets (orders, users, products, etc.) from `bigquery-public-data.thelook_ecommerce` using either Apache Airflow or native Python.
   - **Validate**: Checks data completeness, null-rates, and referential integrity to ensure data quality before processing.
   - **Transform & Load**: Cleanses and structures the raw data into a relational Star Schema, pushing it directly to a **PostgreSQL Data Warehouse (Supabase Cloud or Local)**.

2. **Machine Learning Ops**:
   - **Feature Engineering**: Derives RFM variables (Recency, Frequency, Monetary) and constructs churn labels dynamically from warehouse data.
   - **Segmentation & Prediction**: Applies K-Means Clustering for audience segmentation and XGBoost algorithms to predict customer churn probability.
   - **Artifact Export**: Saves machine learning outputs (`churn_model.pkl`, `customer_scores.csv`, `reports/`) for operational deployment.

3. **Application & Presentation**:
   - **REST API (FastAPI)**: Ingests the exported ML artifacts to serve real-time prediction capabilities via live HTTP endpoints hosted on **Render.com**.
   - **BI Dashboard (Streamlit)**: Connects directly to the PostgreSQL warehouse to visualize revenue, product metrics, and historical analyses on **Streamlit Cloud**.

---

## 📂 Repository Structure

This repository follows industry standards for Data Science and Machine Learning projects:

```text
E-Commerce-Customer-Intelligence-System/
├── dags/                   # Apache Airflow DAGs (ecommerce_etl.py)
├── data/
│   ├── processed/          # Cleaned CSV files (RFM, Scores)
│   └── raw/                # Raw extracts from BigQuery
├── docs/                   # Additional documentation & Architecture Images
├── models/
│   ├── logs/               # ML and ETL execution logs
│   └── *.pkl               # Serialized ML models (Churn, KMeans, Scaler)
├── notebooks/              # Exploratory Data Analysis (EDA) Jupyter Notebooks
├── references/             # Data dictionaries and external manuals
├── reports/
│   └── figures/            # Output plots (ROC, Confusion Matrix, Pareto)
├── scripts/                # Setup & Init scripts (Airflow, Supabase DB)
├── src/                    # Source Code Package
│   ├── back_end/           
│   │   ├── api/            # FastAPI endpoints (main.py)
│   │   ├── config/         # System configurations
│   │   ├── etl/            # Pandas/SQLAlchemy ETL logic (extract, transform, load, validate)
│   │   ├── ml/             # ML modeling scripts (features, churn, segmentation)
│   │   └── pipelines/      # Orchestration runners (run_all.py, pipeline.py)
│   └── front_end/          
│       ├── config/         # UI configs
│       ├── dashboard.py    # Main Streamlit Dashboard application
│       └── insights.py     # UI logic for Pareto & Business Insights
├── tests/                  # Unit and integration tests
├── Dockerfile              # Custom Airflow image with Python dependencies
├── docker-compose.yml      # Local Airflow Orchestration & Metadata PostgreSQL
├── Procfile                # Render.com FastAPI deployment configuration
├── requirements.txt        # Python dependencies (App & ML)
├── requirements-airflow.txt# Python dependencies (Airflow specific)
└── setup.py                # Package installer
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.9+
- PostgreSQL Database (Local or Cloud via Supabase)
- Docker (optional, for Airflow execution)
- Google Cloud Credentials (`key.json`) placed in the root directory for BigQuery access.

### 2. Environment Setup
Clone the repository and install dependencies as a local package to resolve Python path issues automatically:

```bash
git clone https://github.com/Rxseboy/E-Commerce-Customer-Intelligence-System.git
cd E-Commerce-Customer-Intelligence-System

# Optional but Recommended: Initialize and activate a virtual environment
python -m venv venv

# On macOS and Linux:
source venv/bin/activate

# On Windows (Command Prompt):
venv\Scripts\activate.bat

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Install the app as an editable python package
pip install -e .
pip install -r requirements.txt
```

### 3. Environment Variables
Copy the `.env.example` file to `.env` and fill in your database details:
```bash
cp .env.example .env
```

---

## 🔧 Usage

### Running the Database Setup
```bash
python scripts/setup_db.py
```

### Running the Full ETL Pipeline (Airflow)
Extracts from BigQuery, transforms to Star Schema, and loads to Postgres.
```bash
docker compose up airflow-init
docker compose up -d
```
> **Airflow UI:** Open [http://localhost:8080](http://localhost:8080)
> **Default Login:** Username: `admin` | Password: `admin` 
*(You can override this by writing to your `.env` file)*

*Alternatively, run the pure Python orchestrator without Airflow:*
```bash
python src/back_end/pipelines/pipeline.py
```

### Running Machine Learning Pipeline
Executes feature building, K-Means clustering, and Churn prediction, saving models to `models/` and metrics to `data/processed/`.
```bash
python src/back_end/pipelines/run_all.py
```

### Launching the Dashboard locally
Launch the interactive Streamlit dashboard:
```bash
streamlit run src/front_end/dashboard.py
```

### Starting the FastAPI Server locally
To start the REST API serving the machine learning models:
```bash
uvicorn src.back_end.api.main:app --host 0.0.0.0 --port 10000 --reload
```

### Stopping and Restarting
To stop the Airflow pipeline **without** losing your database data:
```bash
docker compose stop
```
To start it back up later:
```bash
docker compose start
```

*Alternatively, if you need to shut down and remove the containers network (while safely keeping your database volumes):*
```bash
docker compose down
```

---

## 📊 Results & Models
- **Segmentation**: Categorizes customers into groups (Champion, Loyal, Potential, At Risk, Lost) using K-Means on RFM vectors.
- **Churn Prediction**: XGBoost model predicting probability of customer lapse based on historical transaction intervals.
- Metrics, Pareto Curves, and ROC plots are exported dynamically into the `reports/figures/` folder globally during execution.

---

*Authored by Rizqi Fajar.*
