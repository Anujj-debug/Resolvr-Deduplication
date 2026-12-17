"""
High-Performance Similarity Metrics Module for Duplicate Records Detection.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from rapidfuzz.distance import Levenshtein, JaroWinkler
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

def levenshtein_similarity(s1: str, s2: str) -> float:
    """Normalized Levenshtein similarity: sim = 1 - (edit_dist / max_len). Range [0.0, 1.0]."""
    s1, s2 = str(s1 or ""), str(s2 or "")
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return float(Levenshtein.normalized_similarity(s1, s2))

def jaro_winkler_similarity(s1: str, s2: str, prefix_weight: float = 0.1) -> float:
    """Jaro-Winkler similarity with prefix bonus. Range [0.0, 1.0]."""
    s1, s2 = str(s1 or ""), str(s2 or "")
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return float(JaroWinkler.similarity(s1, s2, prefix_weight=prefix_weight))

def jaccard_token_similarity(s1: str, s2: str) -> float:
    """Jaccard similarity over word tokens: |A ∩ B| / |A ∪ B|. Range [0.0, 1.0]."""
    s1, s2 = str(s1 or "").lower(), str(s2 or "").lower()
    tokens1 = set(s1.split())
    tokens2 = set(s2.split())
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    return float(len(intersection) / len(union))

def token_sort_similarity(s1: str, s2: str) -> float:
    """Token Sort Ratio: Alphabetical token sort before comparison. Range [0.0, 1.0]."""
    s1, s2 = str(s1 or ""), str(s2 or "")
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return float(fuzz.token_sort_ratio(s1, s2) / 100.0)

def weighted_field_score(
    r1: Dict[str, Any],
    r2: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None
) -> Tuple[float, Dict[str, float]]:
    """
    Weighted combination rule from PPT Slide 9:
    Score = 0.4 * JW(name) + 0.3 * TokenSort(addr) + 0.2 * Lev(phone) + 0.1 * JW(city)
    """
    if weights is None:
        weights = {"name": 0.4, "address": 0.3, "phone": 0.2, "city": 0.1}

    name1 = r1.get("name_clean", r1.get("name", ""))
    name2 = r2.get("name_clean", r2.get("name", ""))
    name_score = jaro_winkler_similarity(name1, name2)

    addr1 = r1.get("addr_clean", r1.get("address", r1.get("addr", "")))
    addr2 = r2.get("addr_clean", r2.get("address", r2.get("addr", "")))
    addr_score = token_sort_similarity(addr1, addr2)

    phone1 = r1.get("phone_clean", r1.get("phone", ""))
    phone2 = r2.get("phone_clean", r2.get("phone", ""))
    phone_score = levenshtein_similarity(phone1, phone2)

    city1 = r1.get("city_clean", r1.get("city", ""))
    city2 = r2.get("city_clean", r2.get("city", ""))
    city_score = jaro_winkler_similarity(city1, city2)

    breakdown = {
        "name_jw": round(name_score, 4),
        "address_token_sort": round(addr_score, 4),
        "phone_lev": round(phone_score, 4),
        "city_jw": round(city_score, 4)
    }

    total = (
        weights["name"] * name_score +
        weights["address"] * addr_score +
        weights["phone"] * phone_score +
        weights["city"] * city_score
    )
    return round(total, 4), breakdown

class TfidfSimilarityModel:
    """
    Vectorized TF-IDF Cosine Similarity over character n-grams.
    Precomputes matrix for instant O(1) pairwise lookups.
    """
    def __init__(self, ngram_range=(2, 4), min_df=1):
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=min_df,
            lowercase=True
        )
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.id_to_row: Dict[Any, int] = {}

    def fit_records(self, records: List[Dict[str, Any]]):
        """Fit on records and precalculate the full sparse matrix."""
        texts = [r.get("full_text", "") for r in records]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.id_to_row = {r["record_id"]: idx for idx, r in enumerate(records)}
        return self

    def compute_pair_similarity_by_id(self, id_a: Any, id_b: Any) -> float:
        """Fast sparse dot product for two record IDs."""
        if self.tfidf_matrix is None or id_a not in self.id_to_row or id_b not in self.id_to_row:
            return 0.0
        row_a = self.id_to_row[id_a]
        row_b = self.id_to_row[id_b]
        vec_a = self.tfidf_matrix[row_a]
        vec_b = self.tfidf_matrix[row_b]
        sim = float(vec_a.dot(vec_b.T).toarray()[0, 0])
        return round(sim, 4)

    def compute_pair_similarity(self, text1: str, text2: str) -> float:
        """Fallback for arbitrary strings."""
        if not text1 or not text2:
            return 0.0
        vecs = self.vectorizer.transform([text1, text2])
        return round(float(cosine_similarity(vecs[0:1], vecs[1:2])[0][0]), 4)
