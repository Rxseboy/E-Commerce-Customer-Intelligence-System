# ==============================================================================
# Dockerfile
# Custom Apache Airflow 2.9.1 image dengan semua dependency ETL pipeline
# ==============================================================================
FROM apache/airflow:2.9.1-python3.10

USER root

# Install library sistem yang dibutuhkan psycopg2
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libpq-dev \
       gcc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Copy dan install requirements Python
COPY requirements-airflow.txt /requirements-airflow.txt
RUN pip install --no-cache-dir -r /requirements-airflow.txt
