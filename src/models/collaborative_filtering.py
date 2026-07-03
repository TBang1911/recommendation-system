import os
import pickle
import numpy as np
import polars as pl
from typing import List
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from src.utils.logging import logger

class ALSRetrievalModel:
    def __init__(self, factors: int = 64, regularization: float = 0.1, iterations: int = 15):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.model = None
        self.user_to_idx = {}
        self.idx_to_user = []
        self.item_to_idx = {}
        self.idx_to_item = []

    def fit(self, transactions: pl.DataFrame):
        logger.info("Preparing sparse matrix for ALS training...")
        
        # 1. Map users and items to index coordinates
        unique_users = transactions["customer_id"].unique().to_list()
        unique_items = transactions["article_id"].unique().to_list()

        self.user_to_idx = {u: i for i, u in enumerate(unique_users)}
        self.idx_to_user = unique_users
        self.item_to_idx = {item: i for i, item in enumerate(unique_items)}
        self.idx_to_item = unique_items

        user_idxs = [self.user_to_idx[u] for u in transactions["customer_id"].to_list()]
        item_idxs = [self.item_to_idx[item] for item in transactions["article_id"].to_list()]
        
        # Binary interaction values (purchase counts)
        values = np.ones(len(transactions), dtype=np.float32)

        # Build sparse user-item interaction matrix
        num_users = len(unique_users)
        num_items = len(unique_items)
        user_item_matrix = csr_matrix((values, (user_idxs, item_idxs)), shape=(num_users, num_items))

        # 2. Train Implicit ALS Model
        logger.info(f"Training Implicit ALS (factors={self.factors}, iterations={self.iterations})...")
        self.model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            use_gpu=False,
            random_state=42
        )
        self.model.fit(user_item_matrix)
        logger.info("ALS model training finished.")

    def recommend(self, customer_id: str, top_k: int = 100) -> List[int]:
        """Generate candidates for a given customer_id."""
        if customer_id not in self.user_to_idx or self.model is None:
            # Cold-start fallback (returns empty list, caller can use popularity recommender)
            return []

        user_idx = self.user_to_idx[customer_id]
        
        # Generate candidates using implicit library API
        # We need a user-item matrix row or use recommend method directly
        ids, scores = self.model.recommend(
            user_idx,
            user_items=csr_matrix((0, len(self.idx_to_item))), # Dummy since we just want top collaborative filters
            N=top_k,
            filter_already_liked_items=False
        )
        
        candidates = [self.idx_to_item[idx] for idx in ids]
        return candidates

    def save(self, filepath: str):
        logger.info(f"Saving ALS model to {filepath}...")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        state = {
            "model": self.model,
            "user_to_idx": self.user_to_idx,
            "idx_to_user": self.idx_to_user,
            "item_to_idx": self.item_to_idx,
            "idx_to_item": self.idx_to_item,
            "factors": self.factors,
            "regularization": self.regularization,
            "iterations": self.iterations
        }
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)

    def load(self, filepath: str):
        logger.info(f"Loading ALS model from {filepath}...")
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        self.model = state["model"]
        self.user_to_idx = state["user_to_idx"]
        self.idx_to_user = state["idx_to_user"]
        self.item_to_idx = state["item_to_idx"]
        self.idx_to_item = state["idx_to_item"]
        self.factors = state.get("factors", self.factors)
        self.regularization = state.get("regularization", self.regularization)
        self.iterations = state.get("iterations", self.iterations)
