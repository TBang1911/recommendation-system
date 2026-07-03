import polars as pl
from typing import List

class PopularityRecommender:
    def __init__(self):
        self.popular_items: List[int] = []

    def fit(self, transactions: pl.DataFrame):
        """Find top popular items from transactions."""
        top_items = (
            transactions.group_by("article_id")
            .len()
            .sort("len", descending=True)
            .limit(100)
        )
        self.popular_items = top_items["article_id"].to_list()

    def recommend(self, customer_id: str, top_k: int = 20) -> List[int]:
        """Recommend top K popular items."""
        return self.popular_items[:top_k]
