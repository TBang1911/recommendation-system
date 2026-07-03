import os
import polars as pl
import yaml
from src.utils.logging import logger

def clean_dataset(config_path: str = "configs/config.yaml"):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    raw_dir = config['data']['raw_dir']
    processed_dir = config['data']['processed_dir']
    os.makedirs(processed_dir, exist_ok=True)

    logger.info("Starting raw CSV cleaning process...")

    # Define paths
    cust_path = os.path.join(raw_dir, "customers.csv")
    art_path = os.path.join(raw_dir, "articles.csv")
    trans_path = os.path.join(raw_dir, "transactions.csv")

    if not (os.path.exists(cust_path) and os.path.exists(art_path) and os.path.exists(trans_path)):
        raise FileNotFoundError("Raw CSV files not found. Please run the synthetic data generator first.")

    # 1. Clean Customers
    logger.info("Cleaning customers...")
    cust = pl.read_csv(cust_path)
    
    # Fill missing values: age with median, status with UNKNOWN
    median_age = cust["age"].median() or 30.0
    cust = cust.with_columns([
        pl.col("age").fill_null(median_age),
        pl.col("FN").fill_null(0.0),
        pl.col("Active").fill_null(0.0),
        pl.col("club_member_status").fill_null("UNKNOWN"),
        pl.col("fashion_news_frequency").fill_null("NONE")
    ])
    
    # Save as parquet
    cust_out = os.path.join(processed_dir, "customers.parquet")
    cust.write_parquet(cust_out)
    logger.info(f"Saved cleaned customers to {cust_out}")

    # 2. Clean Articles
    logger.info("Cleaning articles...")
    art = pl.read_csv(art_path)
    
    # Simple categorical fill nulls if any
    art = art.with_columns([
        pl.col(col).fill_null("UNKNOWN") for col in art.columns if art[col].dtype == pl.Utf8
    ])
    
    art_out = os.path.join(processed_dir, "articles.parquet")
    art.write_parquet(art_out)
    logger.info(f"Saved cleaned articles to {art_out}")

    # 3. Clean Transactions
    logger.info("Cleaning transactions...")
    trans = pl.read_csv(trans_path)
    
    # Parse dates and ensure data types
    trans = trans.with_columns([
        pl.col("t_dat").str.to_date("%Y-%m-%d"),
        pl.col("article_id").cast(pl.Int64),
        pl.col("price").cast(pl.Float32),
        pl.col("sales_channel_id").cast(pl.Int8)
    ])
    
    trans_out = os.path.join(processed_dir, "transactions.parquet")
    trans.write_parquet(trans_out)
    logger.info(f"Saved cleaned transactions to {trans_out}")
    logger.info("Cleaning process completed successfully.")

if __name__ == "__main__":
    clean_dataset()
