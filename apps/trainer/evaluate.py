import os
import argparse
import json
import yaml
import polars as pl
from src.models.collaborative_filtering import ALSRetrievalModel
from src.models.ranking import LGBMRankingModel
from src.evaluation.metrics import calculate_metrics
from src.utils.logging import logger

def evaluate_pipeline(config_path: str, model_dir: str):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    processed_dir = config['data']['processed_dir']
    trans_path = os.path.join(processed_dir, "transactions.parquet")
    user_features_path = os.path.join(processed_dir, "user_features.parquet")
    item_features_path = os.path.join(processed_dir, "item_features.parquet")

    if not (os.path.exists(trans_path) and os.path.exists(user_features_path) and os.path.exists(item_features_path)):
        raise FileNotFoundError("Processed datasets not found. Run training/cleaning pipeline first.")

    trans = pl.read_parquet(trans_path)
    user_features = pl.read_parquet(user_features_path)
    item_features = pl.read_parquet(item_features_path)

    # Load models
    logger.info("Loading models for validation evaluation...")
    als_model = ALSRetrievalModel()
    als_model.load(os.path.join(model_dir, "als_model.pkl"))
    
    ranker = LGBMRankingModel.load(os.path.join(model_dir, "lgbm_model.pkl"))

    # Split transactions to get validation set (last 7 days of data)
    max_date = trans["t_dat"].max()
    split_date = max_date - pl.duration(days=7)
    val_trans = trans.filter(pl.col("t_dat") >= split_date)

    val_users = val_trans["customer_id"].unique().to_list()
    val_ground_truth = (
        val_trans.group_by("customer_id")
        .agg(pl.col("article_id").implode().alias("actual_items"))
    )
    user_to_gt = {
        row["customer_id"]: set(row["actual_items"]) for row in val_ground_truth.to_dicts()
    }

    # Generate recommendations
    recommendations = []
    targets = []
    
    retrieval_cfg = config['models']['retrieval']
    ranking_cfg = config['models']['ranking']
    k_candidates = retrieval_cfg['top_k_candidates']
    k_recommendations = ranking_cfg['top_k_recommendations']

    logger.info(f"Generating recommendations for {len(val_users)} validation users...")
    
    # We will score all validation users (or first 500 for benchmarking efficiency)
    eval_users = val_users[:500]
    for user in eval_users:
        # Step A: Retrieve candidates
        candidates = als_model.recommend(user, top_k=k_candidates)
        if not candidates:
            # Fallback popularity
            continue
            
        # Step B: Hydrate user and item features
        user_feat = user_features.filter(pl.col("customer_id") == user).to_pandas()
        if user_feat.empty:
            continue
            
        candidates_df = item_features.filter(pl.col("article_id").is_in(candidates)).to_pandas()
        if candidates_df.empty:
            continue
            
        for col in user_feat.columns:
            if col != "customer_id":
                candidates_df[col] = user_feat[col].values[0]
        candidates_df["customer_id"] = user
        
        # Step C: Rank candidates
        scores = ranker.score(candidates_df)
        candidates_df["score"] = scores
        
        # Sort and select top K
        top_recs = (
            candidates_df.sort_values(by="score", ascending=False)
            .head(k_recommendations)["article_id"]
            .to_list()
        )
        
        recommendations.append(top_recs)
        targets.append(user_to_gt[user])

    # Compute final metrics
    metrics = calculate_metrics(recommendations, targets, k=k_recommendations)
    logger.info(f"Evaluation finished. Final metrics: {metrics}")
    
    # Save to metrics report file
    os.makedirs(processed_dir, exist_ok=True)
    report_path = os.path.join(processed_dir, "metrics.json")
    with open(report_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Saved evaluation metrics report to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Evaluation Pipeline CLI")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config yaml")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory where models are saved")
    args = parser.parse_args()
    
    evaluate_pipeline(args.config, args.model_dir)
