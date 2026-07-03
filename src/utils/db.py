import os
import redis
import psycopg2
from psycopg2 import pool
from typing import Dict, Any, List
import yaml
from src.utils.logging import logger

class DatabaseManager:
    def __init__(self, config_path: str = "configs/config.yaml"):
        # Load database configurations
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        db_cfg = self.config['data']['database']
        
        # Override with environment variables for Docker Compose
        self.host = os.getenv("POSTGRES_HOST", db_cfg['host'])
        self.port = int(os.getenv("POSTGRES_PORT", db_cfg['port']))
        self.db_name = os.getenv("POSTGRES_DB", db_cfg['name'])
        self.user = os.getenv("POSTGRES_USER", db_cfg['user'])
        self.password = os.getenv("POSTGRES_PASSWORD", db_cfg['password'])
        
        self.pool = None
        
    def init_pool(self):
        try:
            self.pool = psycopg2.pool.SimpleConnectionPool(
                1, 20,
                host=self.host,
                port=self.port,
                database=self.db_name,
                user=self.user,
                password=self.password
            )
            logger.info("PostgreSQL Connection Pool initialized successfully.")
        except Exception as e:
            logger.error("Failed to initialize PostgreSQL Connection Pool", {"error": str(e)})

    def get_connection(self):
        if not self.pool:
            self.init_pool()
        return self.pool.getconn()

    def put_connection(self, conn):
        if self.pool:
            self.pool.putconn(conn)

    def execute_query(self, query: str, params: tuple = None) -> List[tuple]:
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(query, params)
            if query.strip().upper().startswith("SELECT"):
                results = cursor.fetchall()
            else:
                conn.commit()
                results = []
            return results
        except Exception as e:
            conn.rollback()
            logger.error("Database query execution failed", {"query": query, "error": str(e)})
            raise e
        finally:
            cursor.close()
            self.put_connection(conn)


class RedisManager:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        redis_cfg = self.config['data']['redis']
        self.host = os.getenv("REDIS_HOST", redis_cfg['host'])
        self.port = int(os.getenv("REDIS_PORT", redis_cfg['port']))
        self.db = int(os.getenv("REDIS_DB", redis_cfg['db']))
        
        self.client = None

    def get_client(self) -> redis.Redis:
        if not self.client:
            self.client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                decode_responses=True
            )
            logger.info(f"Connected to Redis at {self.host}:{self.port}")
        return self.client
