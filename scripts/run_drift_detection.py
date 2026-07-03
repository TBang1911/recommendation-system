import os
import yaml
import polars as pl
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from src.utils.logging import logger

def detect_drift(config_path: str = "configs/config.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    processed_dir = config['data']['processed_dir']
    user_features_path = os.path.join(processed_dir, "user_features.parquet")
    
    if not os.path.exists(user_features_path):
        raise FileNotFoundError("User features parquet not found. Run training first.")
        
    # Read user features
    logger.info("Loading reference and current datasets for drift detection...")
    user_df = pl.read_parquet(user_features_path).to_pandas()
    
    # We will simulate "Reference" (training population) and "Current" (live/incoming population)
    # Split the dataset in half to check for drift between two halves
    half = len(user_df) // 2
    reference_data = user_df.iloc[:half]
    current_data = user_df.iloc[half:]
    
    # Select subset of numeric columns to evaluate
    eval_cols = ["age", "user_purchase_count", "user_recency", "user_avg_price", "user_total_spend"]
    
    ref_sub = reference_data[eval_cols]
    curr_sub = current_data[eval_cols]
    
    # Create Evidently Data Drift Report
    logger.info("Running Evidently AI Data Drift Report...")
    drift_report = Report(metrics=[
        DataDriftPreset()
    ])
    
    drift_report.run(reference_data=ref_sub, current_data=curr_sub)
    
    # Save Report
    os.makedirs("docs", exist_ok=True)
    report_html = "docs/drift_report.html"
    drift_report.save_html(report_html)
    logger.info(f"Evidently AI HTML Report saved to {report_html}")
    
    # Save Report as JSON
    report_json = "data/processed/drift_report.json"
    drift_report.save_json(report_json)
    logger.info(f"Evidently AI JSON Report saved to {report_json}")

if __name__ == "__main__":
    detect_drift()
