import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
from apps.api.main import app

client = TestClient(app)

def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "postgres" in data
    assert "redis" in data

@patch("apps.api.main.fs")
@patch("apps.api.main.als_model")
@patch("apps.api.main.lgbm_model")
def test_recommendation_endpoint_cache_miss(mock_lgbm, mock_als, mock_fs):
    # Setup mocks
    mock_fs.get_cached_recommendations.return_value = None
    mock_als.recommend.return_value = [101, 102, 103]
    
    # Mock FeatureStore dataframe hydration
    import pandas as pd
    hydrated_mock = pd.DataFrame([
        {"article_id": 101, "age": 25.0, "user_purchase_count": 5},
        {"article_id": 102, "age": 25.0, "user_purchase_count": 5},
        {"article_id": 103, "age": 25.0, "user_purchase_count": 5}
    ])
    mock_fs.hydrate_ranking_dataframe.return_value = hydrated_mock
    
    # Mock ranker scores
    import numpy as np
    mock_lgbm.score.return_value = np.array([0.9, 0.1, 0.5])
    
    # Global config mock setup
    import apps.api.main as main
    main.config = {
        "models": {
            "retrieval": {"top_k_candidates": 3},
            "ranking": {"top_k_recommendations": 2}
        }
    }

    # Request recommendations
    response = client.get("/recommend/user_123")
    assert response.status_code == 200
    
    data = response.json()
    assert data["user_id"] == "user_123"
    assert len(data["products"]) == 2
    # Item 101 has highest score 0.9, Item 103 has 0.5, Item 102 has 0.1
    # Ranked order: [101, 103]
    assert data["products"] == [101, 103]
    assert data["source"] == "pipeline"
    assert "latency_ms" in data

def test_feedback_endpoint():
    response = client.post("/feedback", json={
        "user_id": "user_123",
        "product_id": 99999,
        "event_type": "click"
    })
    assert response.status_code == 200
    assert response.json()["status"] == "success"
