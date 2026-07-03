import os
import shutil
import pytest
import polars as pl
from scripts.generate_synthetic_data import generate_data
from src.data.clean import clean_dataset
from src.feature.build_features import build_features

TEMP_DIR = "data/test_temp"
CONFIG_CONTENT = f"""
project:
  name: "test-project"
  version: "0.1.0"
data:
  raw_dir: "{TEMP_DIR}/raw"
  processed_dir: "{TEMP_DIR}/processed"
  database:
    host: "localhost"
    port: 5432
    name: "recsys_db"
    user: "recsys_user"
    password: "recsys_password"
  redis:
    host: "localhost"
    port: 6379
    db: 0
features:
  user_features:
    - age
    - purchase_count
    - recency
    - avg_order_value
  item_features:
    - price
    - category_popularity
    - ctr
  interaction_features:
    - view_count
    - click_count
    - purchase_count
models:
  retrieval:
    factors: 8
    regularization: 0.1
    iterations: 2
    top_k_candidates: 10
  ranking:
    learning_rate: 0.1
    num_leaves: 7
    n_estimators: 10
    top_k_recommendations: 5
mlflow:
  tracking_uri: "http://localhost:5000"
  experiment_name: "test-experiment"
"""

@pytest.fixture(scope="module", autouse=True)
def setup_test_environment():
    # Setup
    os.makedirs(TEMP_DIR, exist_ok=True)
    config_path = os.path.join(TEMP_DIR, "config.yaml")
    with open(config_path, "w") as f:
        f.write(CONFIG_CONTENT)
    
    # Generate tiny dataset
    generate_data(
        output_dir=f"{TEMP_DIR}/raw",
        num_customers=50,
        num_articles=20,
        num_transactions=100
    )
    yield config_path
    
    # Teardown
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)

def test_data_cleaning_and_features(setup_test_environment):
    config_path = setup_test_environment
    
    # Run clean
    clean_dataset(config_path)
    
    processed_dir = f"{TEMP_DIR}/processed"
    assert os.path.exists(os.path.join(processed_dir, "customers.parquet"))
    assert os.path.exists(os.path.join(processed_dir, "articles.parquet"))
    assert os.path.exists(os.path.join(processed_dir, "transactions.parquet"))
    
    # Run feature building
    build_features(config_path)
    
    assert os.path.exists(os.path.join(processed_dir, "user_features.parquet"))
    assert os.path.exists(os.path.join(processed_dir, "item_features.parquet"))
    assert os.path.exists(os.path.join(processed_dir, "interaction_features.parquet"))

    # Test features loading
    users = pl.read_parquet(os.path.join(processed_dir, "user_features.parquet"))
    assert "user_purchase_count" in users.columns
    assert "age" in users.columns
