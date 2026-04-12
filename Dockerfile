# ==============================================================================
# UNIFIED DOCKERFILE
# Mencakup: Apache Airflow (ETL), FastAPI (API), Streamlit (Dashboard)
# ==============================================================================
FROM apache/airflow:2.9.1-python3.10

USER root

# Install library sistem yang dibutuhkan psycopg2, numpy, xgboost dll.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libpq-dev \
       gcc \
       build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Salin persyaratan (Requirements)
COPY requirements.txt /requirements.txt
COPY requirements-airflow.txt /requirements-airflow.txt

# Install semua dependensi (API, ML, UI, dan Airflow)
RUN pip install --no-cache-dir -r /requirements-airflow.txt
RUN pip install --no-cache-dir -r /requirements.txt

# Salin seluruh kode proyek ke direktori default Airflow (/opt/airflow)
COPY --chown=airflow:0 . /opt/airflow

# Jadikan /opt/airflow sebagai Working Directory
WORKDIR /opt/airflow
