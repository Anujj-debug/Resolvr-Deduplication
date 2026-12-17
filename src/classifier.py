"""
Classification Module for Duplicate Records Detection.
Implements the Fellegi-Sunter Decision Rule:
- Match: Score >= T_HIGH
- Possible Match (Manual Review): T_LOW <= Score < T_HIGH
- Non-Match: Score < T_LOW
"""

from typing import List, Dict, Any, Tuple
import numpy as np

class FellegiSunterClassifier:
    """3-State decision rule based on the Fellegi-Sunter theoretical framework."""
    def __init__(self, t_high: float = 0.80, t_low: float = 0.60):
        self.t_high = t_high
        self.t_low = t_low

    def classify_pair(self, score: float) -> str:
        """Classify a single score into match, possible, or non-match."""
        if score >= self.t_high:
            return "match"
        elif score >= self.t_low:
            return "possible"
        else:
            return "non-match"

    def classify_batch(self, scores: List[float]) -> List[str]:
        return [self.classify_pair(s) for s in scores]

def evaluate_predictions(
    y_true: List[int],
    y_pred: List[int]
) -> Dict[str, float]:
    """Calculate Precision, Recall, and F1-score."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4)
    }

def find_best_threshold(
    scores: List[float],
    ground_truth_labels: List[int],
    threshold_range: Tuple[float, float] = (0.30, 0.98),
    step: float = 0.01
) -> Dict[str, Any]:
    """Fast vectorized grid search to find the threshold maximizing F1-score."""
    s = np.asarray(scores, dtype=float)
    yt = np.asarray(ground_truth_labels, dtype=int)

    thresholds = np.arange(threshold_range[0], threshold_range[1], step)
    best_f1 = -1.0
    best_thresh = float(thresholds[0])
    best_precision = 0.0
    best_recall = 0.0
    curve = []

    for t in thresholds:
        t_val = round(float(t), 3)
        yp = (s >= t_val)
        tp = np.sum((yt == 1) & yp)
        fp = np.sum((yt == 0) & yp)
        fn = np.sum((yt == 1) & ~yp)

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0

        curve.append({
            "threshold": t_val,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4)
        })

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t_val
            best_precision = prec
            best_recall = rec

    return {
        "best_threshold": best_thresh,
        "best_f1": round(best_f1, 4),
        "best_precision": round(best_precision, 4),
        "best_recall": round(best_recall, 4),
        "curve": curve
    }
