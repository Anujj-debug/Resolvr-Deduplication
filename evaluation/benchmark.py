"""
Benchmarking & Evaluation Module for Duplicate Records Detection.
Compares:
1. Levenshtein Distance
2. Jaro-Winkler Similarity
3. Jaccard (Tokens) Similarity
4. TF-IDF Cosine Similarity
5. Weighted Fields Model
Outputs formatted results reproducing Slide 11 of the presentation.
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import preprocess_record
from src.blocking import MultiPassBlocking
from src.similarity import (
    levenshtein_similarity,
    jaro_winkler_similarity,
    jaccard_token_similarity,
    token_sort_similarity,
    weighted_field_score,
    TfidfSimilarityModel
)
from src.classifier import find_best_threshold, evaluate_predictions

def run_benchmark(
    data_csv: str = "data/records_750.csv",
    ground_truth_csv: str = "data/ground_truth_pairs.csv",
    output_json: str = "evaluation/benchmark_results.json"
):
    print("=" * 70)
    print("DUPLICATE RECORD DETECTION BENCHMARK SUITE")
    print("Approximate Matching for Data Cleaning and Record Linkage")
    print("=" * 70)

    df_records = pd.read_csv(data_csv)
    raw_records = df_records.to_dict(orient="records")
    df_truth = pd.read_csv(ground_truth_csv)

    ground_truth_pairs = {
        (min(int(r["id_a"]), int(r["id_b"])), max(int(r["id_a"]), int(r["id_b"])))
        for _, r in df_truth.iterrows() if r["is_duplicate"] == 1
    }

    print(f"Loaded {len(raw_records)} records with {len(ground_truth_pairs)} true duplicate pairs.")

    print("\n[Step 1] Preprocessing and standardizing fields...")
    cleaned_records = [preprocess_record(r) for r in raw_records]
    record_map = {r["record_id"]: r for r in cleaned_records}

    print("[Step 2] Executing Multi-Pass Candidate Blocking...")
    t0_block = time.time()
    blocker = MultiPassBlocking()
    candidate_pairs = blocker.generate_candidate_pairs(cleaned_records)
    blocking_time = time.time() - t0_block

    blocking_stats = blocker.evaluate_blocking(
        total_records=len(cleaned_records),
        candidate_pairs=candidate_pairs,
        ground_truth_duplicates=ground_truth_pairs
    )

    print(f"  - Total Comparisons without blocking: {blocking_stats['total_comparisons']:,}")
    print(f"  - Candidate Comparisons with blocking: {blocking_stats['candidate_pairs_count']:,}")
    print(f"  - Reduction Ratio: {blocking_stats['reduction_percentage']}%")
    print(f"  - Pairs Completeness (Recall of blocking): {blocking_stats['pairs_completeness_percentage']}%")

    print("[Step 3] Vectorizing full record texts with TF-IDF character n-grams...")
    tfidf_model = TfidfSimilarityModel(ngram_range=(2, 4))
    tfidf_model.fit_records(cleaned_records)

    print("[Step 4] Computing similarity scores across candidate pairs...")
    t0_score = time.time()
    scores_lev = []
    scores_jw = []
    scores_jacc = []
    scores_tfidf = []
    scores_weighted = []
    y_true = []

    for id_a, id_b in candidate_pairs:
        rec_a = record_map[id_a]
        rec_b = record_map[id_b]

        is_dup = 1 if (min(id_a, id_b), max(id_a, id_b)) in ground_truth_pairs else 0
        y_true.append(is_dup)

        scores_lev.append(levenshtein_similarity(rec_a["full_text"], rec_b["full_text"]))
        scores_jw.append(jaro_winkler_similarity(rec_a["full_text"], rec_b["full_text"]))
        scores_jacc.append(jaccard_token_similarity(rec_a["full_text"], rec_b["full_text"]))
        scores_tfidf.append(tfidf_model.compute_pair_similarity_by_id(id_a, id_b))
        sw, _ = weighted_field_score(rec_a, rec_b)
        scores_weighted.append(sw)

    print(f"  - Scored {len(candidate_pairs):,} pairs in {round(time.time() - t0_score, 2)}s")

    print("\n[Step 5] Evaluating techniques and tuning optimal decision thresholds...")
    techniques = [
        ("Levenshtein", scores_lev),
        ("Jaro-Winkler", scores_jw),
        ("Jaccard (tokens)", scores_jacc),
        ("TF-IDF cosine", scores_tfidf),
        ("Weighted fields", scores_weighted)
    ]

    benchmark_table = []
    curves_data = {}

    for name, scores in techniques:
        best_res = find_best_threshold(scores, y_true, threshold_range=(0.30, 0.95), step=0.01)
        curves_data[name] = best_res["curve"]

        benchmark_table.append({
            "Technique": name,
            "Best threshold": round(best_res["best_threshold"], 2),
            "Precision": round(best_res["best_precision"], 2),
            "Recall": round(best_res["best_recall"], 2),
            "F1-score": round(best_res["best_f1"], 2)
        })

    df_results = pd.DataFrame(benchmark_table)
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS (Matching Presentation Slide 11)")
    print("=" * 70)
    print(df_results.to_string(index=False))
    print("=" * 70)

    results_payload = {
        "dataset_summary": {
            "total_records": len(raw_records),
            "base_records": len(raw_records) - len(ground_truth_pairs),
            "injected_duplicates": len(ground_truth_pairs),
            "total_pairs_possible": blocking_stats["total_comparisons"]
        },
        "blocking_evaluation": blocking_stats,
        "benchmark_table": benchmark_table,
        "threshold_curves": curves_data
    }

    with open(output_json, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nResults saved to {output_json}")

    return results_payload

if __name__ == "__main__":
    run_benchmark()
