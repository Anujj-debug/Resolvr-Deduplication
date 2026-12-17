"""
DODR: Detection of Duplicate Records Using Similarity-Based Techniques.
"""

from .preprocessing import clean_text, clean_phone, soundex, preprocess_record
from .similarity import (
    levenshtein_similarity,
    jaro_winkler_similarity,
    jaccard_token_similarity,
    token_sort_similarity,
    weighted_field_score,
    TfidfSimilarityModel
)
from .blocking import MultiPassBlocking
from .classifier import FellegiSunterClassifier, evaluate_predictions, find_best_threshold
from .merging import cluster_duplicate_records, create_golden_record, merge_and_export_cleaned_dataset
from .pipeline import DuplicateDetectionPipeline
