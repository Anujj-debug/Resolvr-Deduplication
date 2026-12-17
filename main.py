"""
DODR: Detection of Duplicate Records Using Similarity-Based Techniques
Main CLI Entrypoint.

Usage:
    python main.py benchmark    - Run comprehensive evaluation comparing all 5 techniques
    python main.py generate     - Generate synthetic 750 records dataset with 150 injected duplicates
    python main.py web          - Launch interactive Web Dashboard on http://localhost:5000
    python main.py report       - Compile publication-ready PDF Project Report
    python main.py run          - Run complete end-to-end pipeline in CLI mode
"""

import sys
import os
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Detection of Duplicate Records Using Similarity-Based Techniques (BCS554 Mini Project)"
    )
    parser.add_argument(
        "action",
        choices=["benchmark", "generate", "web", "report", "run"],
        nargs="?",
        default="benchmark",
        help="Action to perform (default: benchmark)"
    )
    parser.add_argument("--port", type=int, default=5000, help="Web server port (default: 5000)")
    parser.add_argument("--technique", default="weighted", choices=["weighted", "tfidf", "levenshtein", "jaro_winkler", "jaccard"])
    parser.add_argument("--t_high", type=float, default=0.79, help="High threshold for match (default: 0.79)")
    parser.add_argument("--t_low", type=float, default=0.60, help="Low threshold for review (default: 0.60)")
    args = parser.parse_args()

    if args.action == "generate":
        from data.synthetic_data_generator import generate_dataset
        print("Generating synthetic dataset (750 records with 150 duplicates)...")
        generate_dataset()

    elif args.action == "benchmark":
        from evaluation.benchmark import run_benchmark
        run_benchmark()

    elif args.action == "web":
        from web.app import app
        print(f"Starting DODR Web Dashboard on http://127.0.0.1:{args.port} ...")
        app.run(host="127.0.0.1", port=args.port, debug=False)

    elif args.action == "report":
        from generate_report_pdf import generate_pdf_report
        generate_pdf_report()

    elif args.action == "run":
        import pandas as pd
        from src.pipeline import DuplicateDetectionPipeline
        df = pd.read_csv("data/records_750.csv")
        df_truth = pd.read_csv("data/ground_truth_pairs.csv")
        truth = {(min(int(r["id_a"]), int(r["id_b"])), max(int(r["id_a"]), int(r["id_b"])))
                 for _, r in df_truth.iterrows() if r["is_duplicate"] == 1}

        pipeline = DuplicateDetectionPipeline(
            technique=args.technique,
            t_high=args.t_high,
            t_low=args.t_low
        )
        print(f"Running pipeline with technique={args.technique}, T_HIGH={args.t_high}, T_LOW={args.t_low}...")
        res = pipeline.run(df.to_dict(orient="records"), ground_truth_duplicates=truth)

        print("\nPipeline Summary:")
        print(f"- Total Records: {res['total_records']}")
        print(f"- Candidate Pairs (after blocking): {res['candidate_pairs_count']:,} (Reduction: {res['blocking_stats']['reduction_percentage']}%)")
        print(f"- Pairs Completeness (Recall): {res['blocking_stats']['pairs_completeness_percentage']}%")
        print(f"- Detected Duplicate Matches: {res['matches_count']}")
        print(f"- Possible Matches (Review): {res['possible_count']}")
        print(f"- Resolved Duplicate Clusters: {res['clusters_count']}")
        print(f"- Final Cleaned Dataset Size: {res['cleaned_records_count']} records")
        if res["evaluation_metrics"]:
            m = res["evaluation_metrics"]
            print(f"- Precision: {m['precision']:.2f} | Recall: {m['recall']:.2f} | F1: {m['f1_score']:.2f}")

if __name__ == "__main__":
    main()
