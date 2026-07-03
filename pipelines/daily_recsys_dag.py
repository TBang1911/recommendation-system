from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.http import SimpleHttpOperator

default_args = {
    'owner': 'recsys_team',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'daily_recommendation_pipeline',
    default_args=default_args,
    description='A daily pipeline to clean, engineer, train, evaluate, and reload the recommendation system models',
    schedule_interval='@daily',
    catchup=False,
) as dag:

    # 1. Download / Generate Data
    task_download_data = BashOperator(
        task_id='download_or_generate_data',
        bash_command='python /app/scripts/generate_synthetic_data.py',
    )

    # 2. Clean & Preprocess Data
    task_clean_data = BashOperator(
        task_id='clean_data',
        bash_command='python /app/src/data/clean.py',
    )

    # 3. Feature Engineering
    task_build_features = BashOperator(
        task_id='build_features',
        bash_command='python /app/src/feature/build_features.py',
    )

    # 4. Train Models (ALS + LightGBM)
    task_train_models = BashOperator(
        task_id='train_models',
        bash_command='python /app/apps/trainer/train.py',
    )

    # 5. Evaluate Models
    task_evaluate_models = BashOperator(
        task_id='evaluate_models',
        bash_command='python /app/apps/trainer/evaluate.py',
    )

    # 6. Run Drift Detection (Evidently AI)
    task_detect_drift = BashOperator(
        task_id='detect_drift',
        bash_command='python /app/scripts/run_drift_detection.py',
    )

    # 7. Reload Serving Models dynamically
    task_reload_models = SimpleHttpOperator(
        task_id='reload_serving_models',
        http_conn_id='recsys_api_conn',
        endpoint='reload',
        method='POST',
        headers={"Content-Type": "application/json"},
        response_check=lambda response: response.json().get("status") == "success",
    )

    # Define orchestration sequence
    task_download_data >> task_clean_data >> task_build_features >> task_train_models >> task_evaluate_models >> task_detect_drift >> task_reload_models
