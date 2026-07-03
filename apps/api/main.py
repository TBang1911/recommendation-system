import os
import time
import json
import yaml
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from src.data.feature_store import FeatureStore
from src.models.collaborative_filtering import ALSRetrievalModel
from src.models.ranking import LGBMRankingModel
from src.models.baseline import PopularityRecommender
from src.utils.logging import logger

app = FastAPI(
    title="AI Recommendation System Platform API",
    description="Production-grade serving gateway for dual-stage recommendations",
    version="1.0.0"
)

# 1. Prometheus Metrics Setup
REQUEST_COUNT = Counter("rec_requests_total", "Total recommendation requests", ["endpoint", "status"])
LATENCY_HISTOGRAM = Histogram("rec_latency_seconds", "Recommendation latency in seconds", ["endpoint"])
CACHE_HIT_COUNT = Counter("rec_cache_hits_total", "Total recommendation cache hits/misses", ["type"])

# Global objects to hold models & configurations
config = {}
fs = None
als_model = None
lgbm_model = None
popularity_model = None

# Fallback popularity list
DEFAULT_POPULAR_ITEMS = []

def load_config_and_models():
    global config, fs, als_model, lgbm_model, popularity_model, DEFAULT_POPULAR_ITEMS
    config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        fs = FeatureStore(config_path)
    except Exception as e:
        logger.error("Failed to load configuration file", {"error": str(e)})

    # Load ALS model
    try:
        als_path = os.getenv("ALS_MODEL_PATH", "models/als_model.pkl")
        if os.path.exists(als_path):
            als_model = ALSRetrievalModel()
            als_model.load(als_path)
            logger.info("Loaded Retrieval model successfully.")
        else:
            logger.warning(f"ALS model path {als_path} does not exist yet. Run training pipeline to generate it.")
    except Exception as e:
        logger.error("Failed to load ALS model", {"error": str(e)})

    # Load LGBM ranking model
    try:
        lgbm_path = os.getenv("LGBM_MODEL_PATH", "models/lgbm_model.pkl")
        if os.path.exists(lgbm_path):
            lgbm_model = LGBMRankingModel.load(lgbm_path)
            logger.info("Loaded Ranking model successfully.")
        else:
            logger.warning(f"LightGBM ranking model path {lgbm_path} does not exist yet.")
    except Exception as e:
        logger.error("Failed to load LightGBM model", {"error": str(e)})

    # Simulate basic popularity fallback from item features in database if postgres is up
    try:
        res = fs.db.execute_query(
            "SELECT article_id FROM item_features ORDER BY item_purchase_count DESC LIMIT 20;"
        )
        DEFAULT_POPULAR_ITEMS = [row[0] for row in res]
        logger.info(f"Loaded popular items cache count: {len(DEFAULT_POPULAR_ITEMS)}")
    except Exception as e:
        logger.warning(f"Failed to query database for default popular items: {e}")
        # Synthetic fallback
        DEFAULT_POPULAR_ITEMS = [123456789, 987654321, 555555555, 666666666, 777777777]

@app.on_event("startup")
def startup_event():
    load_config_and_models()

# Pydantic schemas
class RecommendationResponse(BaseModel):
    user_id: str
    products: List[int]
    source: str
    latency_ms: float

class FeedbackRequest(BaseModel):
    user_id: str
    product_id: int
    event_type: str  # e.g., 'click', 'view', 'purchase'

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def get_recommendations(user_id: str, background_tasks: BackgroundTasks):
    start_time = time.time()
    REQUEST_COUNT.labels(endpoint="/recommend", status="200").inc()
    
    if not fs:
        raise HTTPException(status_code=500, detail="Feature store not initialized.")

    # 1. Cache Check (Redis)
    cached_recs = fs.get_cached_recommendations(user_id)
    if cached_recs:
        CACHE_HIT_COUNT.labels(type="hit").inc()
        latency = (time.time() - start_time) * 1000
        LATENCY_HISTOGRAM.labels(endpoint="/recommend").observe(time.time() - start_time)
        return RecommendationResponse(
            user_id=user_id,
            products=cached_recs,
            source="cache",
            latency_ms=round(latency, 2)
        )

    CACHE_HIT_COUNT.labels(type="miss").inc()

    # 2. Stage 1: Candidate Generation (Retrieval)
    candidates = []
    if als_model:
        top_k_candidates = config['models']['retrieval']['top_k_candidates']
        candidates = als_model.recommend(user_id, top_k=top_k_candidates)

    # Fallback to popular items if no candidates generated (e.g. cold start user)
    if not candidates:
        logger.info(f"Using popularity fallback retrieval for user {user_id}")
        candidates = DEFAULT_POPULAR_ITEMS

    # 3. Stage 2: Feature Hydration & Ranking
    final_recs = []
    if lgbm_model and candidates:
        try:
            # Hydrate candidates with user & item features
            hydrated_df = fs.hydrate_ranking_dataframe(user_id, candidates)
            
            if not hydrated_df.empty:
                # Score candidates using LGBMRankingModel
                scores = lgbm_model.score(hydrated_df)
                hydrated_df["score"] = scores
                
                # Sort and select Top K
                top_k_recs = config['models']['ranking']['top_k_recommendations']
                final_recs = (
                    hydrated_df.sort_values(by="score", ascending=False)
                    .head(top_k_recs)["article_id"]
                    .to_list()
                )
        except Exception as e:
            logger.error("Ranking step failed, falling back to raw candidates", {"error": str(e)})

    # Fallback to raw candidates if ranking fails
    if not final_recs:
        final_recs = candidates[:config.get('models', {}).get('ranking', {}).get('top_k_recommendations', 20)]

    # 4. Cache recommendations in Redis
    background_tasks.add_task(fs.cache_recommendations, user_id, final_recs)

    # Calculate Latency
    latency_ms = (time.time() - start_time) * 1000
    LATENCY_HISTOGRAM.labels(endpoint="/recommend").observe(time.time() - start_time)

    # Log to Postgres asynchronously
    background_tasks.add_task(fs.log_recommendation, user_id, final_recs, latency_ms)

    return RecommendationResponse(
        user_id=user_id,
        products=final_recs,
        source="pipeline",
        latency_ms=round(latency_ms, 2)
    )

@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest, background_tasks: BackgroundTasks):
    REQUEST_COUNT.labels(endpoint="/feedback", status="200").inc()
    logger.info("Received user feedback event", {
        "user_id": feedback.user_id,
        "product_id": feedback.product_id,
        "event_type": feedback.event_type
    })
    
    # Store feedback in DB for future training runs (data drift / retraining)
    def log_feedback_to_db(fb: FeedbackRequest):
        query = """
            INSERT INTO recommendation_logs (customer_id, recommendations, latency_ms) 
            VALUES (%s, %s, %s);
        """
        # Overload table log for demonstration/drift tracking
        msg = f"FEEDBACK_EVENT: {fb.event_type} on item {fb.product_id}"
        fs.db.execute_query(query, (fb.user_id, msg, 0.0))

    if fs:
        background_tasks.add_task(log_feedback_to_db, feedback)

    return {"status": "success", "message": "Feedback registered"}

@app.get("/health")
def health_check():
    health = {"status": "healthy", "postgres": "down", "redis": "down"}
    try:
        if fs:
            fs.db.execute_query("SELECT 1;")
            health["postgres"] = "up"
    except Exception as e:
        logger.warning(f"Health check failed to query Postgres: {e}")

    try:
        if fs:
            fs.redis.get_client().ping()
            health["redis"] = "up"
    except Exception as e:
        logger.warning(f"Health check failed to ping Redis: {e}")

    if health["postgres"] == "down" or health["redis"] == "down":
        # Return 200 with status info to allow Docker initialization checks
        return health
    return health

@app.post("/reload")
def reload_models():
    """Admin route to reload models dynamically after training."""
    load_config_and_models()
    return {"status": "success", "message": "Models reloaded successfully"}

@app.get("/metrics")
def get_metrics():
    """Exporter endpoint for Prometheus scraping."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
