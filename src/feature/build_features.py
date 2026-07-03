import os
import polars as pl
import yaml
from src.utils.logging import logger

def build_features(config_path: str = "configs/config.yaml"):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    processed_dir = config['data']['processed_dir']
    
    cust_path = os.path.join(processed_dir, "customers.parquet")
    art_path = os.path.join(processed_dir, "articles.parquet")
    trans_path = os.path.join(processed_dir, "transactions.parquet")
    
    if not (os.path.exists(cust_path) and os.path.exists(art_path) and os.path.exists(trans_path)):
        raise FileNotFoundError("Cleaned parquet files not found. Run clean_dataset first.")
        
    logger.info("Loading cleaned datasets...")
    cust = pl.read_parquet(cust_path)
    art = pl.read_parquet(art_path)
    trans = pl.read_parquet(trans_path)
    
    max_date = trans["t_dat"].max()
    logger.info(f"Computing features relative to transaction max date: {max_date}")

    # 1. User Features
    logger.info("Building User Features...")
    user_features = trans.group_by("customer_id").agg([
        pl.len().alias("user_purchase_count"),
        ((max_date - pl.col("t_dat").max()).dt.total_days()).alias("user_recency"),
        pl.col("price").mean().alias("user_avg_price"),
        pl.col("price").sum().alias("user_total_spend")
    ])
    # Join with base customer metadata (age, club status, etc.)
    user_features = cust.join(user_features, on="customer_id", how="left").with_columns([
        pl.col("user_purchase_count").fill_null(0),
        pl.col("user_recency").fill_null(365), # default large recency if no transactions
        pl.col("user_avg_price").fill_null(0.0),
        pl.col("user_total_spend").fill_null(0.0)
    ])
    
    user_features_path = os.path.join(processed_dir, "user_features.parquet")
    user_features.write_parquet(user_features_path)
    logger.info(f"Saved user features to {user_features_path}")

    # 2. Item (Article) Features
    logger.info("Building Item Features...")
    item_features = trans.group_by("article_id").agg([
        pl.len().alias("item_purchase_count"),
        pl.col("price").mean().alias("item_avg_price")
    ])
    # Join with base article metadata
    item_features = art.join(item_features, on="article_id", how="left").with_columns([
        pl.col("item_purchase_count").fill_null(0),
        pl.col("item_avg_price").fill_null(0.0)
    ])
    
    # Let's add product group popularity
    group_popularity = item_features.group_by("product_group_name").agg(
        pl.col("item_purchase_count").sum().alias("group_purchase_count")
    )
    item_features = item_features.join(group_popularity, on="product_group_name", how="left").with_columns([
        pl.col("group_purchase_count").fill_null(0)
    ])
    
    item_features_path = os.path.join(processed_dir, "item_features.parquet")
    item_features.write_parquet(item_features_path)
    logger.info(f"Saved item features to {item_features_path}")

    # 3. Interaction Features
    logger.info("Building Interaction Features...")
    interaction_features = trans.group_by(["customer_id", "article_id"]).agg([
        pl.len().alias("user_item_purchase_count"),
        ((max_date - pl.col("t_dat").max()).dt.total_days()).alias("user_item_recency")
    ])
    
    interaction_features_path = os.path.join(processed_dir, "interaction_features.parquet")
    interaction_features.write_parquet(interaction_features_path)
    logger.info(f"Saved interaction features to {interaction_features_path}")
    logger.info("Feature engineering completed successfully.")

if __name__ == "__main__":
    build_features()
