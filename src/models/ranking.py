import os
import pickle
import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRanker
from src.utils.logging import logger

class LGBMRankingModel:
    def __init__(self, learning_rate: float = 0.05, num_leaves: int = 31, n_estimators: int = 100):
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.n_estimators = n_estimators
        self.model = None
        self.categorical_features = [
            "club_member_status",
            "fashion_news_frequency",
            "product_group_name",
            "colour_group_name",
            "index_group_name",
            "department_name",
            "section_name",
            "garment_group_name"
        ]
        self.numeric_features = [
            "age",
            "user_purchase_count",
            "user_recency",
            "user_avg_price",
            "user_total_spend",
            "item_purchase_count",
            "item_avg_price",
            "group_purchase_count"
        ]

    def build_training_dataset(self, trans_df: pl.DataFrame, user_df: pl.DataFrame, item_df: pl.DataFrame, neg_ratio: int = 3):
        """Construct positive and negative interaction records, join user & item features, and calculate groups."""
        logger.info("Constructing training features and negative samples...")
        
        # 1. Positives (Transactions)
        pos = trans_df.select(["customer_id", "article_id"]).unique()
        pos = pos.with_columns(pl.lit(1).alias("label").cast(pl.Int8))

        # 2. Negatives (Negative sampling)
        unique_users = trans_df["customer_id"].unique().to_list()
        unique_items = trans_df["article_id"].unique().to_list()

        neg_users = []
        neg_items = []
        for user in unique_users:
            # Randomly select items the user has not purchased
            user_positives = set(pos.filter(pl.col("customer_id") == user)["article_id"].to_list())
            candidates = [it for it in unique_items if it not in user_positives]
            num_negs = min(len(user_positives) * neg_ratio, len(candidates))
            if num_negs > 0:
                sampled = np.random.choice(candidates, size=num_negs, replace=False)
                neg_users.extend([user] * num_negs)
                neg_items.extend(sampled)

        neg = pl.DataFrame({
            "customer_id": neg_users,
            "article_id": neg_items,
            "label": pl.Series(values=[0] * len(neg_users), dtype=pl.Int8)
        })

        # 3. Combine positive and negative records
        dataset = pl.concat([pos, neg])
        
        # 4. Join User and Item Features
        dataset = dataset.join(user_df, on="customer_id", how="left")
        dataset = dataset.join(item_df, on="article_id", how="left")

        # Ensure all required features are present in dataset (fills with None if missing)
        for col in self.numeric_features:
            if col not in dataset.columns:
                dataset = dataset.with_columns(pl.lit(None).cast(pl.Float64).alias(col))
        for col in self.categorical_features:
            if col not in dataset.columns:
                dataset = dataset.with_columns(pl.lit("UNKNOWN").alias(col))

        # Fill potential NaNs
        dataset = dataset.with_columns([
            pl.col("age").fill_null(30.0),
            pl.col("user_purchase_count").fill_null(0),
            pl.col("user_recency").fill_null(365),
            pl.col("user_avg_price").fill_null(0.0),
            pl.col("user_total_spend").fill_null(0.0),
            pl.col("item_purchase_count").fill_null(0),
            pl.col("item_avg_price").fill_null(0.0),
            pl.col("group_purchase_count").fill_null(0),
            pl.col("club_member_status").fill_null("UNKNOWN"),
            pl.col("fashion_news_frequency").fill_null("NONE"),
            pl.col("product_group_name").fill_null("UNKNOWN"),
            pl.col("colour_group_name").fill_null("UNKNOWN"),
            pl.col("index_group_name").fill_null("UNKNOWN"),
            pl.col("department_name").fill_null("UNKNOWN"),
            pl.col("section_name").fill_null("UNKNOWN"),
            pl.col("garment_group_name").fill_null("UNKNOWN")
        ])

        # LightGBM Ranker requires dataset to be grouped (sorted) by user_id
        dataset = dataset.sort("customer_id")
        
        # Calculate size of each group (number of items per user)
        groups = dataset.group_by("customer_id", maintain_order=True).len()["len"].to_list()
        
        pandas_df = dataset.to_pandas()
        
        # Convert categoricals to 'category' pandas dtype for LGBM
        for col in self.categorical_features:
            pandas_df[col] = pandas_df[col].astype("category")

        feature_cols = self.categorical_features + self.numeric_features
        X = pandas_df[feature_cols]
        y = pandas_df["label"]

        return X, y, groups

    def fit(self, X: pd.DataFrame, y: pd.Series, groups: list):
        logger.info(f"Training LightGBM Ranker with {len(X)} rows...")
        self.model = LGBMRanker(
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            n_estimators=self.n_estimators,
            objective="lambdarank",
            metric="ndcg",
            random_state=42
        )
        
        self.model.fit(
            X, y,
            group=groups,
            categorical_feature=self.categorical_features
        )
        logger.info("Ranking model training finished successfully.")

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Assign scores (relevance probability) to hydrated candidate records."""
        if self.model is None:
            raise ValueError("LGBMRankingModel is not trained/loaded.")
        
        # Convert categoricals to 'category' pandas dtype
        df_scored = df.copy()
        for col in self.categorical_features:
            if col in df_scored.columns:
                df_scored[col] = df_scored[col].astype("category")

        feature_cols = self.categorical_features + self.numeric_features
        # Ensure all columns are present
        for col in feature_cols:
            if col not in df_scored.columns:
                df_scored[col] = np.nan

        X = df_scored[feature_cols]
        # Predict ranking scores (raw margins)
        return self.model.predict(X)

    def save(self, filepath: str):
        logger.info(f"Saving ranking model to {filepath}...")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> 'LGBMRankingModel':
        logger.info(f"Loading ranking model from {filepath}...")
        with open(filepath, 'rb') as f:
            return pickle.load(f)
