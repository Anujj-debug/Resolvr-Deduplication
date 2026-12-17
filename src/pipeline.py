"""
End-to-End Duplicate Records Detection Pipeline.
Coordinates Preprocessing -> Blocking -> Similarity Scoring -> Classification -> Clustering.
"""

from typing import List, Dict, Any, Tuple, Optional
import time
from .preprocessing import preprocess_record
from .blocking import MultiPassBlocking
from .similarity import (
    levenshtein_similarity,
    jaro_winkler_similarity,
    jaccard_token_similarity,
    token_sort_similarity,
    weighted_field_score,
    TfidfSimilarityModel
)
from .classifier import FellegiSunterClassifier, evaluate_predictions
from .merging import cluster_duplicate_records, merge_and_export_cleaned_dataset

class DuplicateDetectionPipeline:
    def __init__(
        self,
        technique: str = "weighted",
        t_high: float = 0.79,
        t_low: float = 0.60,
        custom_weights: Dict[str, float] = None
    ):
        self.technique = technique
        self.t_high = t_high
        self.t_low = t_low
        self.weights = custom_weights or {
            "name": 0.4,
            "address": 0.3,
            "phone": 0.2,
            "city": 0.1
        }
        self.blocker = MultiPassBlocking()
        self.classifier = FellegiSunterClassifier(t_high=t_high, t_low=t_low)
        self.tfidf_model = TfidfSimilarityModel(ngram_range=(2, 4))

    def run(
        self,
        raw_records: List[Dict[str, Any]],
        ground_truth_duplicates: Optional[set] = None,
        active_passes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        t_start = time.time()

        # Step 1: Preprocessing & Standardization
        clean_records = [preprocess_record(r) for r in raw_records]
        record_map = {r["record_id"]: r for r in clean_records}

        # Step 2: Blocking Candidate Generation
        candidate_pairs = self.blocker.generate_candidate_pairs(clean_records, active_passes=active_passes)

        blocking_stats = self.blocker.evaluate_blocking(
            total_records=len(clean_records),
            candidate_pairs=candidate_pairs,
            ground_truth_duplicates=ground_truth_duplicates or set()
        )

        # Precompute TF-IDF Matrix for instant sparse dot products
        self.tfidf_model.fit_records(clean_records)

        # Step 3: Similarity Scoring over Candidate Pairs
        scored_pairs = []
        matched_pairs_ids = []
        possible_pairs_ids = []

        for id_a, id_b in candidate_pairs:
            rec_a = record_map[id_a]
            rec_b = record_map[id_b]

            lev = levenshtein_similarity(rec_a["full_text"], rec_b["full_text"])
            jw = jaro_winkler_similarity(rec_a["full_text"], rec_b["full_text"])
            jacc = jaccard_token_similarity(rec_a["full_text"], rec_b["full_text"])
            tfidf_sim = self.tfidf_model.compute_pair_similarity_by_id(id_a, id_b)
            w_score, breakdown = weighted_field_score(rec_a, rec_b, self.weights)

            if self.technique == "levenshtein":
                score = lev
            elif self.technique == "jaro_winkler":
                score = jw
            elif self.technique == "jaccard":
                score = jacc
            elif self.technique == "tfidf":
                score = tfidf_sim
            else:
                score = w_score

            label = self.classifier.classify_pair(score)
            if label == "match":
                matched_pairs_ids.append((id_a, id_b))
            elif label == "possible":
                possible_pairs_ids.append((id_a, id_b))

            is_true_dup = False
            if ground_truth_duplicates:
                pair_tuple = (min(id_a, id_b), max(id_a, id_b))
                is_true_dup = pair_tuple in ground_truth_duplicates

            scored_pairs.append({
                "record_a_id": id_a,
                "record_b_id": id_b,
                "record_a": rec_a,
                "record_b": rec_b,
                "score": score,
                "label": label,
                "is_true_duplicate": is_true_dup,
                "metrics": {
                    "levenshtein": lev,
                    "jaro_winkler": jw,
                    "jaccard": jacc,
                    "tfidf": tfidf_sim,
                    "weighted": w_score,
                    "breakdown": breakdown
                }
            })

        # Step 4: Clustering & Golden Records
        clusters = cluster_duplicate_records(raw_records, matched_pairs_ids)
        cleaned_dataset = merge_and_export_cleaned_dataset(raw_records, clusters)

        # Step 5: Evaluation if ground truth is present
        eval_metrics = None
        if ground_truth_duplicates:
            y_true = [1 if p["is_true_duplicate"] else 0 for p in scored_pairs]
            y_pred = [1 if p["label"] == "match" else 0 for p in scored_pairs]
            eval_metrics = evaluate_predictions(y_true, y_pred)

        elapsed_sec = round(time.time() - t_start, 3)

        return {
            "technique": self.technique,
            "thresholds": {"t_high": self.t_high, "t_low": self.t_low},
            "total_records": len(raw_records),
            "candidate_pairs_count": len(candidate_pairs),
            "matches_count": len(matched_pairs_ids),
            "possible_count": len(possible_pairs_ids),
            "clusters_count": len(clusters),
            "cleaned_records_count": len(cleaned_dataset),
            "execution_time_seconds": elapsed_sec,
            "blocking_stats": blocking_stats,
            "evaluation_metrics": eval_metrics,
            "scored_pairs": scored_pairs,
            "clusters": clusters,
            "cleaned_dataset": cleaned_dataset
        }
