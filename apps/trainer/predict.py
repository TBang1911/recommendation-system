import os
import argparse
import yaml
import polars as pl
import pandas as pd
from src.models.collaborative_filtering import ALSRetrievalModel
from src.models.ranking import LGBMRankingModel
from src.utils.logging import logger

def batch_predict(config_path: str, model_dir: str, customer_id: str = None, output_file: str = None):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    processed_dir = config['data']['processed_dir']
    user_features_path = os.path.join(processed_dir, "user_features.parquet")
    item_features_path = os.path.join(processed_dir, "item_features.parquet")

    if not (os.path.exists(user_features_path) and os.path.exists(item_features_path)):
        raise FileNotFoundError("Processed datasets not found. Run training/cleaning pipeline first.")

    user_features = pl.read_parquet(user_features_path)
    item_features = pl.read_parquet(item_features_path)

    # Load models
    als_model = ALSRetrievalModel()
    als_model.load(os.path.join(model_dir, "als_model.pkl"))
    ranker = LGBMRankingModel.load(os.path.join(model_dir, "lgbm_model.pkl"))

    retrieval_cfg = config['models']['retrieval']
    ranking_cfg = config['models']['ranking']
    k_candidates = retrieval_cfg['top_k_candidates']
    k_recommendations = ranking_cfg['top_k_recommendations']

    if customer_id:
        users = [customer_id]
    else:
        # Sample of 100 users for demonstration
        users = user_features["customer_id"].head(100).to_list()

    logger.info(f"Predicting recommendations for {len(users)} users...")
    results = []

    for user in users:
        candidates = als_model.recommend(user, top_k=k_candidates)
        if not candidates:
            # Fallback popularity if no candidates retrieved
            logger.warning(f"No retrieval candidates found for customer {user}")
            continue
            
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
        
        # Score candidates
        scores = ranker.score(candidates_df)
        candidates_df["score"] = scores
        
        # Rank and get top K
        top_recs = (
            candidates_df.sort_values(by="score", ascending=False)
            .head(k_recommendations)["article_id"]
            .to_list()
        )
        
        results.append({
            "customer_id": user,
            "recommendations": top_recs
        })

    # Save outputs
    res_df = pd.DataFrame(results)
    if output_file:
        res_df.to_csv(output_file, index=False)
        logger.info(f"Predictions successfully written to {output_file}")
    else:
        logger.info(f"Generated predictions: \n{res_df.head()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Inference Pipeline CLI")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config yaml")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory where models are saved")
    parser.add_argument("--customer-id", type=str, default=None, help="Predict for a specific customer ID")
    parser.add_argument("--output-file", type=str, default=None, help="Save predictions to a CSV file")
    args = parser.parse_args()

    batch_predict(args.config, args.model_dir, args.customer_id, args.output_file)
