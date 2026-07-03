import os
import argparse
import yaml
import polars as pl
import mlflow
from src.data.clean import clean_dataset
from src.feature.build_features import build_features
from src.data.feature_store import FeatureStore
from src.models.collaborative_filtering import ALSRetrievalModel
from src.models.ranking import LGBMRankingModel
from src.evaluation.metrics import calculate_metrics
from src.utils.logging import logger

def train_pipeline(config_path: str):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 1. Clean Data & Build Features
    logger.info("Step 1: Running Data Cleaning & Preprocessing...")
    clean_dataset(config_path)
    
    logger.info("Step 2: Building Features...")
    build_features(config_path)

    # Load Cleaned Data and Features
    processed_dir = config['data']['processed_dir']
    trans = pl.read_parquet(os.path.join(processed_dir, "transactions.parquet"))
    user_features = pl.read_parquet(os.path.join(processed_dir, "user_features.parquet"))
    item_features = pl.read_parquet(os.path.join(processed_dir, "item_features.parquet"))

    # 2. Time-based Split for Train/Validation (H&M kaggle standard)
    max_date = trans["t_dat"].max()
    split_date = max_date - pl.duration(days=7)
    logger.info(f"Splitting transactions by date. Train before {split_date}, Validation after {split_date}")
    
    train_trans = trans.filter(pl.col("t_dat") < split_date)
    val_trans = trans.filter(pl.col("t_dat") >= split_date)

    # 3. MLOps: Set up MLflow
    mlflow_cfg = config['mlflow']
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", mlflow_cfg['tracking_uri']))
    mlflow.set_experiment(mlflow_cfg['experiment_name'])

    with mlflow.start_run() as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")
        
        # Log Hyperparameters
        retrieval_cfg = config['models']['retrieval']
        ranking_cfg = config['models']['ranking']
        mlflow.log_params(retrieval_cfg)
        mlflow.log_params(ranking_cfg)

        # 4. Train Retrieval Model (ALS)
        als_model = ALSRetrievalModel(
            factors=retrieval_cfg['factors'],
            regularization=retrieval_cfg['regularization'],
            iterations=retrieval_cfg['iterations']
        )
        als_model.fit(train_trans)
        
        # Save retrieval model locally
        os.makedirs("models", exist_ok=True)
        als_path = "models/als_model.pkl"
        als_model.save(als_path)
        mlflow.log_artifact(als_path, artifact_path="retrieval_model")

        # 5. Build Training Dataset for Ranker using retrieval candidates
        ranker = LGBMRankingModel(
            learning_rate=ranking_cfg['learning_rate'],
            num_leaves=ranking_cfg['num_leaves'],
            n_estimators=ranking_cfg['n_estimators']
        )
        
        # Build features (joining user, item, and generating negative samples)
        X, y, groups = ranker.build_training_dataset(
            train_trans,
            user_features,
            item_features,
            neg_ratio=3
        )
        
        # Train Ranker
        ranker.fit(X, y, groups)
        
        # Save ranking model locally
        ranker_path = "models/lgbm_model.pkl"
        ranker.save(ranker_path)
        mlflow.log_artifact(ranker_path, artifact_path="ranking_model")

        # 6. Save Features to Postgres Feature Store for Serving
        logger.info("Saving features to database Feature Store...")
        try:
            fs = FeatureStore(config_path)
            fs.save_features_to_db(user_features, item_features)
        except Exception as e:
            logger.warning(f"Database write skipped or failed (Postgres may not be running yet): {e}")

        # 7. Evaluate on Validation Set
        logger.info("Evaluating models on validation set...")
        val_users = val_trans["customer_id"].unique().to_list()
        
        # Ground truth
        val_ground_truth = (
            val_trans.group_by("customer_id")
            .agg(pl.col("article_id").implode().alias("actual_items"))
        )
        user_to_gt = {
            row["customer_id"]: set(row["actual_items"]) for row in val_ground_truth.to_dicts()
        }

        # Generate predictions (Retrieve candidates -> Rank -> Select top 20)
        recommendations = []
        targets = []
        
        for user in val_users[:200]: # Evaluate on sample of 200 users for speed
            # Step A: ALS Candidates
            candidates = als_model.recommend(user, top_k=retrieval_cfg['top_k_candidates'])
            if not candidates:
                continue
            
            # Step B: Hydrate candidates with features
            user_feat = user_features.filter(pl.col("customer_id") == user).to_pandas()
            if user_feat.empty:
                continue
            
            # Build mini-dataframe for LGBM scoring
            candidates_df = item_features.filter(pl.col("article_id").is_in(candidates)).to_pandas()
            for col in user_feat.columns:
                if col != "customer_id":
                    candidates_df[col] = user_feat[col].values[0]
            candidates_df["customer_id"] = user
            
            # Score candidates
            scores = ranker.score(candidates_df)
            candidates_df["score"] = scores
            
            # Rank candidates and get top K
            top_recs = (
                candidates_df.sort_values(by="score", ascending=False)
                .head(ranking_cfg['top_k_recommendations'])["article_id"]
                .to_list()
            )
            
            recommendations.append(top_recs)
            targets.append(user_to_gt[user])

        if recommendations:
            metrics = calculate_metrics(recommendations, targets, k=ranking_cfg['top_k_recommendations'])
            logger.info(f"Validation Metrics: {metrics}")
            # Log metrics to MLflow
            mlflow.log_metrics(metrics)
        else:
            logger.warning("No recommendations generated for validation users. Check data distribution.")

        logger.info("Pipeline training run completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Training Pipeline CLI")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config yaml")
    args = parser.parse_args()
    
    train_pipeline(args.config)
