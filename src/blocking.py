"""
Blocking Module for Candidate Pair Reduction.
Implements multi-pass blocking and sorted neighborhood methods to cut comparisons
from O(N^2) to candidate pairs while preserving pairs completeness (recall).
"""

from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict
import re
from .preprocessing import soundex

class MultiPassBlocking:
    """
    Multi-pass blocking generator matching Slide 7:
    Pass 1: Name Soundex
    Pass 2: Phone Prefix (first 6 digits)
    Pass 3: Address Street Token
    Pass 4: City + Name Initial Key
    """
    def __init__(self, passes: List[str] = None):
        if passes is None:
            self.passes = ["soundex_name", "phone_prefix", "street_token", "city_name_init"]
        else:
            self.passes = passes

    def generate_candidate_pairs(
        self,
        records: List[Dict[str, Any]],
        active_passes: List[str] = None
    ) -> List[Tuple[int, int]]:
        if active_passes is None:
            active_passes = self.passes

        b_soundex = defaultdict(list)
        b_phone = defaultdict(list)
        b_street = defaultdict(list)
        b_city_name = defaultdict(list)

        for r in records:
            r_id = r["record_id"]
            name = str(r.get("name", "")).strip()
            city = str(r.get("city", "")).lower().strip()
            phone = str(r.get("phone", "")).strip()
            addr = str(r.get("address", r.get("addr", ""))).strip()

            # Pass 1: Soundex of first name
            toks = name.split()
            if toks and "soundex_name" in active_passes:
                b_soundex[soundex(toks[0])].append(r_id)

            # Pass 2: Phone prefix (first 6 digits)
            digits = re.sub(r"\D", "", phone)
            if len(digits) >= 6 and "phone_prefix" in active_passes:
                b_phone[digits[:6]].append(r_id)

            # Pass 3: Street token
            if "street_token" in active_passes:
                st = re.sub(r"[\d\.,]", "", addr).lower().strip()
                words = [w for w in st.split() if len(w) > 2 and w not in ["road", "rd", "street", "st", "lane", "nagar", "market"]]
                if words:
                    b_street[words[0]].append(r_id)

            # Pass 4: City + first letter of name
            if "city_name_init" in active_passes and city and name:
                n_init = name.lower().replace(" ", "")[:1]
                b_city_name[f"{city[:4]}_{n_init}"].append(r_id)

        candidate_set: Set[Tuple[int, int]] = set()
        bucket_lists = []
        if "soundex_name" in active_passes: bucket_lists.append(b_soundex)
        if "phone_prefix" in active_passes: bucket_lists.append(b_phone)
        if "street_token" in active_passes: bucket_lists.append(b_street)
        if "city_name_init" in active_passes: bucket_lists.append(b_city_name)

        for b in bucket_lists:
            for rec_ids in b.values():
                n_ids = len(rec_ids)
                if n_ids > 1:
                    for i in range(n_ids):
                        for j in range(i + 1, n_ids):
                            id_a, id_b = rec_ids[i], rec_ids[j]
                            if id_a > id_b:
                                id_a, id_b = id_b, id_a
                            candidate_set.add((id_a, id_b))

        return sorted(list(candidate_set))

    def evaluate_blocking(
        self,
        total_records: int,
        candidate_pairs: List[Tuple[int, int]],
        ground_truth_duplicates: Set[Tuple[int, int]]
    ) -> Dict[str, Any]:
        total_comparisons = (total_records * (total_records - 1)) // 2
        cand_count = len(candidate_pairs)
        cand_set = set(candidate_pairs)

        true_dups_found = sum(1 for p in ground_truth_duplicates if (min(p), max(p)) in cand_set)
        total_true = len(ground_truth_duplicates)

        reduction_ratio = 1.0 - (cand_count / total_comparisons) if total_comparisons > 0 else 0.0
        pairs_completeness = (true_dups_found / total_true) if total_true > 0 else 1.0

        return {
            "total_records": total_records,
            "total_comparisons": total_comparisons,
            "candidate_pairs_count": cand_count,
            "reduction_ratio": round(reduction_ratio, 4),
            "reduction_percentage": round(reduction_ratio * 100, 2),
            "true_duplicates_total": total_true,
            "true_duplicates_found": true_dups_found,
            "pairs_completeness": round(pairs_completeness, 4),
            "pairs_completeness_percentage": round(pairs_completeness * 100, 2)
        }
