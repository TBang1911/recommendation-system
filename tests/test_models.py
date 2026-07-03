import os
import pytest
import polars as pl
import pandas as pd
import numpy as np
from src.models.baseline import PopularityRecommender
from src.models.collaborative_filtering import ALSRetrievalModel
from src.models.ranking import LGBMRankingModel
from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k, calculate_metrics

def test_popularity_recommender():
    transactions = pl.DataFrame({
        "article_id": [1, 2, 2, 3, 3, 3],
        "customer_id": ["u1", "u1", "u2", "u1", "u2", "u3"]
    })
    recommender = PopularityRecommender()
    recommender.fit(transactions)
    recs = recommender.recommend("u1", top_k=2)
    assert recs == [3, 2] # item 3 has count 3, item 2 has count 2, item 1 has count 1

def test_als_retrieval_model():
    transactions = pl.DataFrame({
        "customer_id": ["u1", "u2", "u3", "u1", "u2", "u3"],
        "article_id": [101, 102, 103, 102, 103, 101]
    })
    
    model = ALSRetrievalModel(factors=8, iterations=2)
    model.fit(transactions)
    
    # Recommend candidates
    recs = model.recommend("u1", top_k=2)
    assert isinstance(recs, list)
    
    # Save & Load test
    os.makedirs("models", exist_ok=True)
    temp_path = "models/test_als_model.pkl"
    model.save(temp_path)
    
    loaded_model = ALSRetrievalModel()
    loaded_model.load(temp_path)
    assert loaded_model.factors == 8
    
    # Clean up
    if os.path.exists(temp_path):
        os.remove(temp_path)

def test_lgbm_ranking_model():
    trans = pl.DataFrame({
        "customer_id": ["u1", "u2", "u1", "u2"],
        "article_id": [101, 102, 102, 101]
    })
    users = pl.DataFrame({
        "customer_id": ["u1", "u2"],
        "age": [25.0, 45.0],
        "club_member_status": ["ACTIVE", "ACTIVE"],
        "fashion_news_frequency": ["NONE", "NONE"]
    })
    items = pl.DataFrame({
        "article_id": [101, 102],
        "product_group_name": ["Shoes", "Shoes"],
        "colour_group_name": ["Black", "White"],
        "index_group_name": ["Sport", "Sport"],
        "department_name": ["Sneakers", "Sneakers"],
        "section_name": ["Sec1", "Sec1"],
        "garment_group_name": ["Gar1", "Gar1"]
    })
    
    ranker = LGBMRankingModel(learning_rate=0.1, num_leaves=7, n_estimators=5)
    X, y, groups = ranker.build_training_dataset(trans, users, items, neg_ratio=1)
    
    assert len(X) > 0
    assert len(y) == len(X)
    assert sum(groups) == len(X)
    
    # Fit model
    ranker.fit(X, y, groups)
    
    # Predict/Score
    scores = ranker.score(X)
    assert len(scores) == len(X)
    assert isinstance(scores, np.ndarray)

def test_metrics():
    recommended = [1, 2, 3, 4, 5]
    ground_truth = {2, 4, 9}
    
    # k = 5
    p5 = precision_at_k(recommended, ground_truth, k=5)
    r5 = recall_at_k(recommended, ground_truth, k=5)
    n5 = ndcg_at_k(recommended, ground_truth, k=5)
    
    # 2 hits out of 5 recommended -> 0.4
    assert p5 == 0.4
    # 2 hits out of 3 ground truth -> 2/3
    assert r5 == pytest.approx(2/3)
    assert n5 > 0.0

    calculated = calculate_metrics([recommended], [ground_truth], k=5)
    assert calculated["precision@5"] == 0.4
