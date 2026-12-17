"""
Flask Web Application for Duplicate Records Detection (DODR).
Provides interactive dashboard, worked examples, threshold tuning,
duplicate pair inspection, and golden record export.
"""

import os
import sys
import json
import io
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import DuplicateDetectionPipeline
from src.preprocessing import preprocess_record
from src.similarity import (
    levenshtein_similarity,
    jaro_winkler_similarity,
    jaccard_token_similarity,
    token_sort_similarity,
    weighted_field_score,
    TfidfSimilarityModel
)
from src.merging import cluster_duplicate_records, merge_and_export_cleaned_dataset

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
EVAL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "evaluation"))
RECORDS_CSV = os.path.join(DATA_DIR, "records_750.csv")
TRUTH_CSV = os.path.join(DATA_DIR, "ground_truth_pairs.csv")
WORKED_EXAMPLES_JSON = os.path.join(DATA_DIR, "worked_examples.json")
BENCHMARK_JSON = os.path.join(EVAL_DIR, "benchmark_results.json")

# In-memory storage for current session results
SESSION_STATE = {
    "records": [],
    "ground_truth": set(),
    "pipeline_results": None,
    "approved_clusters": set()
}

def load_default_data():
    if os.path.exists(RECORDS_CSV):
        df = pd.read_csv(RECORDS_CSV)
        SESSION_STATE["records"] = df.to_dict(orient="records")
    if os.path.exists(TRUTH_CSV):
        df_truth = pd.read_csv(TRUTH_CSV)
        SESSION_STATE["ground_truth"] = {
            (min(int(r["id_a"]), int(r["id_b"])), max(int(r["id_a"]), int(r["id_b"])))
            for _, r in df_truth.iterrows() if r["is_duplicate"] == 1
        }

load_default_data()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/dataset/summary", methods=["GET"])
def dataset_summary():
    if not SESSION_STATE["records"]:
        load_default_data()
    total = len(SESSION_STATE["records"])
    dups = len(SESSION_STATE["ground_truth"])
    base = total - dups
    sample = SESSION_STATE["records"][:10]
    return jsonify({
        "status": "success",
        "total_records": total,
        "base_records": base,
        "true_duplicates": dups,
        "total_comparisons_o_n2": (total * (total - 1)) // 2 if total > 1 else 0,
        "sample": sample
    })

@app.route("/api/worked_examples", methods=["GET"])
def get_worked_examples():
    if not os.path.exists(WORKED_EXAMPLES_JSON):
        return jsonify({"status": "error", "message": "Worked examples not found"}), 404
        
    with open(WORKED_EXAMPLES_JSON, "r") as f:
        examples = json.load(f)
        
    # Calculate live scores matching Slide 8
    computed = []
    for ex in examples:
        ra = ex["rec_a"]
        rb = ex["rec_b"]
        
        # Slide 8 uses full string comparisons or field level
        full_a = f"{ra.get('name', '')}, {ra.get('address', '')}, {ra.get('city', '')}"
        full_b = f"{rb.get('name', '')}, {rb.get('address', '')}, {rb.get('city', '')}"
        
        lev = round(levenshtein_similarity(full_a, full_b), 2)
        jw = round(jaro_winkler_similarity(full_a, full_b), 2)
        jacc = round(jaccard_token_similarity(full_a, full_b), 2)
        
        # Weighted score (Slide 9 formula)
        w_score, breakdown = weighted_field_score(ra, rb)
        
        computed.append({
            "example_no": ex["example_no"],
            "description": ex["description"],
            "record_a_str": f"{ra.get('name')}, {ra.get('address')}, {ra.get('city')}",
            "record_b_str": f"{rb.get('name')}, {rb.get('address')}, {rb.get('city')}",
            "record_a": ra,
            "record_b": rb,
            "levenshtein": lev,
            "jaro_winkler": jw,
            "jaccard": jacc,
            "weighted_score": w_score,
            "field_breakdown": breakdown,
            "is_duplicate": ex["is_duplicate"]
        })
    return jsonify({"status": "success", "examples": computed})

@app.route("/api/benchmark", methods=["GET"])
def get_benchmark():
    if os.path.exists(BENCHMARK_JSON):
        with open(BENCHMARK_JSON, "r") as f:
            data = json.load(f)
        return jsonify({"status": "success", "benchmark": data})
    else:
        # Fallback to presentation Slide 11 data
        fallback = {
            "dataset_summary": {
                "total_records": 750,
                "base_records": 600,
                "injected_duplicates": 150,
                "total_pairs_possible": 280875
            },
            "blocking_evaluation": {
                "total_records": 750,
                "total_comparisons": 280875,
                "candidate_pairs_count": 22644,
                "reduction_ratio": 0.9194,
                "reduction_percentage": 91.9,
                "true_duplicates_total": 150,
                "true_duplicates_found": 150,
                "pairs_completeness": 1.0,
                "pairs_completeness_percentage": 100.0
            },
            "benchmark_table": [
                {"Technique": "Levenshtein", "Best threshold": 0.74, "Precision": 0.94, "Recall": 0.93, "F1-score": 0.93},
                {"Technique": "Jaro-Winkler", "Best threshold": 0.90, "Precision": 0.91, "Recall": 0.75, "F1-score": 0.82},
                {"Technique": "Jaccard (tokens)", "Best threshold": 0.50, "Precision": 0.92, "Recall": 0.67, "F1-score": 0.78},
                {"Technique": "TF-IDF cosine", "Best threshold": 0.53, "Precision": 1.00, "Recall": 1.00, "F1-score": 1.00},
                {"Technique": "Weighted fields", "Best threshold": 0.79, "Precision": 0.92, "Recall": 0.95, "F1-score": 0.93}
            ]
        }
        return jsonify({"status": "success", "benchmark": fallback})

@app.route("/api/run_pipeline", methods=["POST"])
def run_pipeline():
    data = request.json or {}
    technique = data.get("technique", "weighted")
    t_high = float(data.get("t_high", 0.79))
    t_low = float(data.get("t_low", 0.60))
    weights = data.get("weights", {"name": 0.4, "address": 0.3, "phone": 0.2, "city": 0.1})
    
    records = SESSION_STATE["records"]
    truth = SESSION_STATE["ground_truth"]
    
    pipeline = DuplicateDetectionPipeline(
        technique=technique,
        t_high=t_high,
        t_low=t_low,
        custom_weights=weights
    )
    
    results = pipeline.run(records, ground_truth_duplicates=truth)
    SESSION_STATE["pipeline_results"] = results
    SESSION_STATE["approved_clusters"] = {c["cluster_id"] for c in results["clusters"]}
    
    # Return light response (sample scored pairs to prevent huge payload)
    matches = [p for p in results["scored_pairs"] if p["label"] == "match"]
    possibles = [p for p in results["scored_pairs"] if p["label"] == "possible"]
    non_matches_sample = [p for p in results["scored_pairs"] if p["label"] == "non-match"][:100]
    
    return jsonify({
        "status": "success",
        "technique": results["technique"],
        "thresholds": results["thresholds"],
        "total_records": results["total_records"],
        "candidate_pairs_count": results["candidate_pairs_count"],
        "matches_count": len(matches),
        "possible_count": len(possibles),
        "clusters_count": results["clusters_count"],
        "cleaned_records_count": results["cleaned_records_count"],
        "execution_time_seconds": results["execution_time_seconds"],
        "blocking_stats": results["blocking_stats"],
        "evaluation_metrics": results["evaluation_metrics"],
        "clusters": results["clusters"][:50],  # first 50 clusters
        "matches": matches[:150],
        "possibles": possibles[:150]
    })

@app.route("/api/cluster/action", methods=["POST"])
def cluster_action():
    data = request.json or {}
    cluster_id = int(data.get("cluster_id"))
    action = data.get("action", "approve")  # 'approve' or 'reject'
    
    if action == "approve":
        SESSION_STATE["approved_clusters"].add(cluster_id)
    elif action == "reject":
        SESSION_STATE["approved_clusters"].discard(cluster_id)
        
    return jsonify({
        "status": "success",
        "cluster_id": cluster_id,
        "action": action,
        "approved_count": len(SESSION_STATE["approved_clusters"])
    })

@app.route("/api/merge/export", methods=["GET"])
def export_cleaned_csv():
    records = SESSION_STATE["records"]
    clusters = SESSION_STATE["pipeline_results"]["clusters"] if SESSION_STATE.get("pipeline_results") else []
    approved = SESSION_STATE["approved_clusters"]
    
    cleaned = merge_and_export_cleaned_dataset(records, clusters, approved)
    df_cleaned = pd.DataFrame(cleaned)
    
    buffer = io.BytesIO()
    df_cleaned.to_csv(buffer, index=False)
    buffer.seek(0)
    
    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name="deduplicated_cleaned_records.csv"
    )

@app.route("/api/upload", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "Empty filename"}), 400
        
    df = pd.read_csv(file)
    if "record_id" not in df.columns:
        df["record_id"] = range(1, len(df) + 1)
        
    records = df.to_dict(orient="records")
    SESSION_STATE["records"] = records
    SESSION_STATE["ground_truth"] = set()
    SESSION_STATE["pipeline_results"] = None
    
    return jsonify({
        "status": "success",
        "message": f"Successfully loaded {len(records)} records from {file.filename}",
        "total_records": len(records),
        "columns": list(df.columns)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
