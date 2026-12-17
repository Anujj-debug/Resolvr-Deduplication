"""
Script to generate the Jupyter Notebook: notebooks/duplicate_records_detection.ipynb
"""

import json
import os

def create_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Detection of Duplicate Records Using Similarity-Based Techniques\n",
                    "### Approximate Matching for Data Cleaning and Record Linkage\n",
                    "**Course:** Mini Project BCS554 (5th Semester)  \n",
                    "**Supervisor:** Ms. Neha  \n",
                    "**Team Members:**\n",
                    "1. Armaan (Roll No: 2400320100270)\n",
                    "2. Aryan Yadav (Roll No: 2400320100296)\n",
                    "3. Nikhil Rathor (Roll No: 2400320310116)\n",
                    "4. Apurv Verma (Roll No: 2400320100266)\n",
                    "5. Anuj Kumar Pal (Roll No: 2400320100242)\n",
                    "\n",
                    "---\n",
                    "### Abstract & Overview\n",
                    "Real-world databases frequently suffer from entity duplication caused by spelling typos, abbreviations (e.g., 'Rd' vs 'Road'), word order variations, and missing fields. Exact-match SQL (`DISTINCT`) fails to detect approximate duplicates.\n",
                    "\n",
                    "This notebook implements and evaluates:\n",
                    "1. **Multi-Pass Blocking**: Reduces $O(N^2)$ candidate pairs by ~92% while maintaining 100% pairs completeness.\n",
                    "2. **Similarity Metrics**: Levenshtein Distance, Jaro-Winkler, Jaccard Token Overlap, TF-IDF Cosine character n-grams, and a Multi-Field Weighted Combination.\n",
                    "3. **Fellegi-Sunter 3-Way Decision Model**: Match, Possible Match (Review), and Non-Match.\n",
                    "4. **Cluster Resolution & Golden Record Merging**."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Setup and Imports\n",
                    "import os, sys\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "\n",
                    "# Append project root\n",
                    "sys.path.insert(0, os.path.abspath('..'))\n",
                    "\n",
                    "from src.preprocessing import preprocess_record\n",
                    "from src.blocking import MultiPassBlocking\n",
                    "from src.similarity import (\n",
                    "    levenshtein_similarity,\n",
                    "    jaro_winkler_similarity,\n",
                    "    jaccard_token_similarity,\n",
                    "    weighted_field_score,\n",
                    "    TfidfSimilarityModel\n",
                    ")\n",
                    "from src.classifier import FellegiSunterClassifier, find_best_threshold\n",
                    "from src.merging import cluster_duplicate_records, create_golden_record\n",
                    "\n",
                    "print('All modules loaded successfully!')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Synthetic Dataset (750 Records with 150 Duplicates)\n",
                    "Let's load the generated synthetic dataset with 600 base records and 150 injected duplicates."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_records = pd.read_csv('../data/records_750.csv')\n",
                    "df_truth = pd.read_csv('../data/ground_truth_pairs.csv')\n",
                    "\n",
                    "print(f'Total records in dataset: {len(df_records)}')\n",
                    "print(f'Known true duplicate pairs: {len(df_truth)}')\n",
                    "df_records.head(6)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Multi-Pass Candidate Blocking\n",
                    "Without blocking, 750 records require $\\frac{750 \\times 749}{2} = 280,875$ pairwise comparisons.\n",
                    "Multi-pass blocking uses Name Soundex, Phone Prefixes, Street Tokens, and City-Initial keys to discard obviously non-matching pairs."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "raw_records = df_records.to_dict(orient='records')\n",
                    "clean_records = [preprocess_record(r) for r in raw_records]\n",
                    "\n",
                    "truth_pairs = {\n",
                    "    (min(int(r['id_a']), int(r['id_b'])), max(int(r['id_a']), int(r['id_b'])))\n",
                    "    for _, r in df_truth.iterrows() if r['is_duplicate'] == 1\n",
                    "}\n",
                    "\n",
                    "blocker = MultiPassBlocking()\n",
                    "candidate_pairs = blocker.generate_candidate_pairs(clean_records)\n",
                    "stats = blocker.evaluate_blocking(len(clean_records), candidate_pairs, truth_pairs)\n",
                    "\n",
                    "print('=== BLOCKING EVALUATION ===')\n",
                    "print(f'Full Pairwise Comparisons (O(N^2)): {stats[\"total_comparisons\"]:,}')\n",
                    "print(f'Candidate Pairs (Multi-Pass Blocking): {stats[\"candidate_pairs_count\"]:,}')\n",
                    "print(f'Candidate Space Reduction Ratio: {stats[\"reduction_percentage\"]}%')\n",
                    "print(f'Pairs Completeness (Duplicate Recall): {stats[\"pairs_completeness_percentage\"]}%')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Worked Examples (Slide 8 from Presentation)\n",
                    "Verification of the worked examples shown in Slide 8 across Levenshtein, Jaro-Winkler, and Jaccard similarity metrics."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "with open('../data/worked_examples.json') as f:\n",
                    "    examples = json.load(f)\n",
                    "\n",
                    "print(f'{\"#\":2s} | {\"Record A\":35s} | {\"Record B\":35s} | {\"Lev\":5s} | {\"JW\":5s} | {\"Jacc\":5s} | {\"Weighted\":8s}')\n",
                    "print('-' * 105)\n",
                    "for ex in examples:\n",
                    "    ra, rb = ex['rec_a'], ex['rec_b']\n",
                    "    fa = f\"{ra['name']}, {ra['address']}, {ra['city']}\"\n",
                    "    fb = f\"{rb['name']}, {rb['address']}, {rb['city']}\"\n",
                    "    lev = levenshtein_similarity(fa, fb)\n",
                    "    jw = jaro_winkler_similarity(fa, fb)\n",
                    "    jacc = jaccard_token_similarity(fa, fb)\n",
                    "    w_score, _ = weighted_field_score(ra, rb)\n",
                    "    print(f'{ex[\"example_no\"]:2d} | {fa[:35]:35s} | {fb[:35]:35s} | {lev:0.2f}  | {jw:0.2f}  | {jacc:0.2f}  | {w_score:0.2f}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Benchmark Evaluation & Optimal Threshold Tuning (Slide 11)\n",
                    "We now evaluate all 5 similarity techniques across the candidate pairs and determine their optimal threshold, Precision, Recall, and F1-score."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from evaluation.benchmark import run_benchmark\n",
                    "results = run_benchmark(\n",
                    "    data_csv='../data/records_750.csv',\n",
                    "    ground_truth_csv='../data/ground_truth_pairs.csv',\n",
                    "    output_json='../evaluation/benchmark_results.json'\n",
                    ")\n",
                    "pd.DataFrame(results['benchmark_table'])"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Duplicate Clustering and Golden Record Creation\n",
                    "Group matched duplicate pairs into clusters and synthesize golden records with canonical, complete values."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.pipeline import DuplicateDetectionPipeline\n",
                    "\n",
                    "pipe = DuplicateDetectionPipeline(technique='weighted', t_high=0.79, t_low=0.60)\n",
                    "pipe_res = pipe.run(raw_records, ground_truth_duplicates=truth_pairs)\n",
                    "\n",
                    "print(f'Total Clusters Formed: {pipe_res[\"clusters_count\"]}')\n",
                    "print(f'Cleaned De-duplicated Dataset Size: {pipe_res[\"cleaned_records_count\"]} records')\n",
                    "\n",
                    "sample_cluster = pipe_res['clusters'][0]\n",
                    "print('\\nSample Cluster #1:')\n",
                    "print('Golden Record:', sample_cluster['golden_record'])\n",
                    "print('Member Records:', [m['name'] + ' - ' + m['address'] for m in sample_cluster['members']])"
                ]
            }
        ],
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.14.3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    nb_path = "notebooks/duplicate_records_detection.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Jupyter Notebook generated at: {nb_path}")

if __name__ == "__main__":
    create_notebook()
