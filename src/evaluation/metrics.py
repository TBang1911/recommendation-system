import numpy as np
from typing import List, Set

def precision_at_k(recommended: List[int], ground_truth: Set[int], k: int = 20) -> float:
    if not ground_truth:
        return 0.0
    recommended_k = recommended[:k]
    hits = sum(1 for item in recommended_k if item in ground_truth)
    return hits / k

def recall_at_k(recommended: List[int], ground_truth: Set[int], k: int = 20) -> float:
    if not ground_truth:
        return 0.0
    recommended_k = recommended[:k]
    hits = sum(1 for item in recommended_k if item in ground_truth)
    return hits / len(ground_truth)

def ndcg_at_k(recommended: List[int], ground_truth: Set[int], k: int = 20) -> float:
    if not ground_truth:
        return 0.0
    recommended_k = recommended[:k]
    dcg = 0.0
    idcg = 0.0
    
    # Calculate DCG
    for idx, item in enumerate(recommended_k):
        if item in ground_truth:
            dcg += 1.0 / np.log2(idx + 2)
            
    # Calculate IDCG (Ideal DCG where all positive items appear first)
    ideal_hits = min(len(ground_truth), k)
    for idx in range(ideal_hits):
        idcg += 1.0 / np.log2(idx + 2)
        
    if idcg == 0.0:
        return 0.0
    return dcg / idcg

def average_precision(recommended: List[int], ground_truth: Set[int], k: int = 20) -> float:
    if not ground_truth:
        return 0.0
    recommended_k = recommended[:k]
    ap = 0.0
    hits = 0
    for idx, item in enumerate(recommended_k):
        if item in ground_truth:
            hits += 1
            ap += hits / (idx + 1)
    
    actual_hits = min(len(ground_truth), k)
    if actual_hits == 0:
        return 0.0
    return ap / actual_hits

def reciprocal_rank(recommended: List[int], ground_truth: Set[int], k: int = 20) -> float:
    if not ground_truth:
        return 0.0
    recommended_k = recommended[:k]
    for idx, item in enumerate(recommended_k):
        if item in ground_truth:
            return 1.0 / (idx + 1)
    return 0.0

def calculate_metrics(recommendations: List[List[int]], targets: List[Set[int]], k: int = 20) -> dict:
    precisions = []
    recalls = []
    ndcgs = []
    maps = []
    mrrs = []
    
    for rec, gt in zip(recommendations, targets):
        precisions.append(precision_at_k(rec, gt, k))
        recalls.append(recall_at_k(rec, gt, k))
        ndcgs.append(ndcg_at_k(rec, gt, k))
        maps.append(average_precision(rec, gt, k))
        mrrs.append(reciprocal_rank(rec, gt, k))
        
    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"map@{k}": float(np.mean(maps)),
        f"mrr@{k}": float(np.mean(mrrs))
    }
