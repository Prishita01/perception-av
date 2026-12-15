"""Runs the local PySpark batch job. Manual trigger only.

Needs Java and PySpark, which the main Airflow image does not have. It lives in
dags_layers/ so the main stack never loads it; the airflow-spark service in
docker-compose.layers.yml mounts it instead.
"""
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id='spark_frame_stats',
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=['perception-av', 'layers'],
) as dag:

    BashOperator(
        task_id='run_frame_stats',
        bash_command=(
            'python /opt/airflow/spark_jobs/frame_stats.py '
            '--input /opt/airflow/snapshot --output /opt/airflow/data/spark_output'
        ),
    )
