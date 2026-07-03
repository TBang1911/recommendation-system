import pandas as pd
import polars as pl
from typing import Dict, Any, List, Optional
import json
from src.utils.db import DatabaseManager, RedisManager
from src.utils.logging import logger

class FeatureStore:
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.db = DatabaseManager(config_path)
        self.redis = RedisManager(config_path)

    def create_tables(self):
        """Create database tables for user features, item features, and metrics/logs."""
        queries = [
            """
            CREATE TABLE IF NOT EXISTS user_features (
                customer_id VARCHAR(64) PRIMARY KEY,
                FN FLOAT,
                Active FLOAT,
                club_member_status VARCHAR(50),
                fashion_news_frequency VARCHAR(50),
                age INTEGER,
                postal_code VARCHAR(50),
                user_purchase_count INTEGER,
                user_recency INTEGER,
                user_avg_price FLOAT,
                user_total_spend FLOAT
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS item_features (
                article_id BIGINT PRIMARY KEY,
                product_code INTEGER,
                prod_name VARCHAR(255),
                product_type_no INTEGER,
                product_type_name VARCHAR(100),
                product_group_name VARCHAR(100),
                colour_group_code INTEGER,
                colour_group_name VARCHAR(100),
                department_no INTEGER,
                department_name VARCHAR(100),
                index_group_name VARCHAR(100),
                section_name VARCHAR(100),
                garment_group_name VARCHAR(100),
                detail_desc TEXT,
                item_purchase_count INTEGER,
                item_avg_price FLOAT,
                group_purchase_count INTEGER
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS recommendation_logs (
                id SERIAL PRIMARY KEY,
                customer_id VARCHAR(64),
                recommendations TEXT,
                latency_ms FLOAT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        ]
        for query in queries:
            self.db.execute_query(query)
        logger.info("Database tables created/verified successfully.")

    def save_features_to_db(self, user_features: pl.DataFrame, item_features: pl.DataFrame):
        """Upsert user and item features to Postgres."""
        self.create_tables()
        conn = self.db.get_connection()
        cursor = conn.cursor()
        try:
            # 1. User features
            logger.info("Saving User Features to PostgreSQL...")
            user_data = user_features.to_pandas()
            # Convert to list of tuples for psycopg2
            user_tuples = [tuple(x) for x in user_data.to_numpy()]
            user_query = """
                INSERT INTO user_features (
                    customer_id, FN, Active, club_member_status, fashion_news_frequency, 
                    age, postal_code, user_purchase_count, user_recency, user_avg_price, user_total_spend
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (customer_id) DO UPDATE SET
                    FN = EXCLUDED.FN,
                    Active = EXCLUDED.Active,
                    club_member_status = EXCLUDED.club_member_status,
                    fashion_news_frequency = EXCLUDED.fashion_news_frequency,
                    age = EXCLUDED.age,
                    postal_code = EXCLUDED.postal_code,
                    user_purchase_count = EXCLUDED.user_purchase_count,
                    user_recency = EXCLUDED.user_recency,
                    user_avg_price = EXCLUDED.user_avg_price,
                    user_total_spend = EXCLUDED.user_total_spend;
            """
            cursor.executemany(user_query, user_tuples)
            
            # 2. Item features
            logger.info("Saving Item Features to PostgreSQL...")
            item_data = item_features.to_pandas()
            # Make sure we clean NaNs or replace with None for database compatibility
            item_data = item_data.where(pd.notnull(item_data), None)
            item_tuples = [tuple(x) for x in item_data.to_numpy()]
            item_query = """
                INSERT INTO item_features (
                    article_id, product_code, prod_name, product_type_no, product_type_name, 
                    product_group_name, colour_group_code, colour_group_name, department_no, 
                    department_name, index_group_name, section_name, garment_group_name, 
                    detail_desc, item_purchase_count, item_avg_price, group_purchase_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (article_id) DO UPDATE SET
                    product_code = EXCLUDED.product_code,
                    prod_name = EXCLUDED.prod_name,
                    product_type_no = EXCLUDED.product_type_no,
                    product_type_name = EXCLUDED.product_type_name,
                    product_group_name = EXCLUDED.product_group_name,
                    colour_group_code = EXCLUDED.colour_group_code,
                    colour_group_name = EXCLUDED.colour_group_name,
                    department_no = EXCLUDED.department_no,
                    department_name = EXCLUDED.department_name,
                    index_group_name = EXCLUDED.index_group_name,
                    section_name = EXCLUDED.section_name,
                    garment_group_name = EXCLUDED.garment_group_name,
                    detail_desc = EXCLUDED.detail_desc,
                    item_purchase_count = EXCLUDED.item_purchase_count,
                    item_avg_price = EXCLUDED.item_avg_price,
                    group_purchase_count = EXCLUDED.group_purchase_count;
            """
            cursor.executemany(item_query, item_tuples)
            conn.commit()
            logger.info("Features successfully upserted to database.")
        except Exception as e:
            conn.rollback()
            logger.error("Failed to write features to database", {"error": str(e)})
            raise e
        finally:
            cursor.close()
            self.db.put_connection(conn)

    def get_user_features(self, customer_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve user features for online prediction."""
        query = "SELECT * FROM user_features WHERE customer_id = %s LIMIT 1;"
        res = self.db.execute_query(query, (customer_id,))
        if not res:
            return None
        
        # Parse into a dictionary
        col_names = [
            "customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency", 
            "age", "postal_code", "user_purchase_count", "user_recency", "user_avg_price", "user_total_spend"
        ]
        return dict(zip(col_names, res[0]))

    def get_items_features(self, article_ids: List[int]) -> List[Dict[str, Any]]:
        """Retrieve item features for a list of article IDs for online hydration."""
        if not article_ids:
            return []
        
        # Build dynamic query
        format_strings = ','.join(['%s'] * len(article_ids))
        query = f"SELECT * FROM item_features WHERE article_id IN ({format_strings});"
        res = self.db.execute_query(query, tuple(article_ids))
        
        col_names = [
            "article_id", "product_code", "prod_name", "product_type_no", "product_type_name", 
            "product_group_name", "colour_group_code", "colour_group_name", "department_no", 
            "department_name", "index_group_name", "section_name", "garment_group_name", 
            "detail_desc", "item_purchase_count", "item_avg_price", "group_purchase_count"
        ]
        
        return [dict(zip(col_names, row)) for row in res]

    def hydrate_ranking_dataframe(self, customer_id: str, article_ids: List[int]) -> pd.DataFrame:
        """Combine user features and item features into a unified Pandas DataFrame for the Ranker."""
        user_feat = self.get_user_features(customer_id)
        if not user_feat:
            # Cold start fallback default features
            user_feat = {
                "customer_id": customer_id, "FN": 0.0, "Active": 0.0, 
                "club_member_status": "UNKNOWN", "fashion_news_frequency": "NONE",
                "age": 30.0, "postal_code": "UNKNOWN",
                "user_purchase_count": 0, "user_recency": 365, "user_avg_price": 0.0, "user_total_spend": 0.0
            }
            
        items_feat_list = self.get_items_features(article_ids)
        items_df = pd.DataFrame(items_feat_list)
        
        # If no items found in DB, return empty DataFrame
        if items_df.empty:
            return pd.DataFrame()
            
        # Add user features as columns to items DataFrame
        for k, v in user_feat.items():
            if k != "customer_id":
                items_df[k] = v
        items_df["customer_id"] = customer_id
        
        return items_df

    # Online caching layer via Redis
    def cache_recommendations(self, customer_id: str, recommendations: List[int], expire_sec: int = 3600):
        try:
            r = self.redis.get_client()
            r.set(f"recs:{customer_id}", json.dumps(recommendations), ex=expire_sec)
        except Exception as e:
            logger.warning(f"Failed to cache recommendations to Redis for user {customer_id}: {e}")

    def get_cached_recommendations(self, customer_id: str) -> Optional[List[int]]:
        try:
            r = self.redis.get_client()
            data = r.get(f"recs:{customer_id}")
            if data:
                return json.loads(data)
        except Exception as e:
            logger.warning(f"Failed to fetch cached recommendations from Redis for user {customer_id}: {e}")
        return None

    def log_recommendation(self, customer_id: str, recommendations: List[int], latency_ms: float):
        """Log serving request recommendations to Postgres."""
        query = "INSERT INTO recommendation_logs (customer_id, recommendations, latency_ms) VALUES (%s, %s, %s);"
        try:
            self.db.execute_query(query, (customer_id, json.dumps(recommendations), latency_ms))
        except Exception as e:
            logger.error("Failed to log recommendations to database", {"error": str(e)})
