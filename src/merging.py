"""
Duplicate Grouping, Review & Golden Record Merging Module.
Groups matched duplicate pairs into entity clusters and builds unified Survivor/Golden records.
"""

from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict
import re

class DisjointSetUnion:
    """Disjoint Set Union (Union-Find) with path compression and rank optimization."""
    def __init__(self, elements: List[int]):
        self.parent = {el: el for el in elements}
        self.rank = {el: 0 for el in elements}

    def find(self, i: int) -> int:
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_j] = root_i
                self.rank[root_i] += 1

def cluster_duplicate_records(
    records: List[Dict[str, Any]],
    matched_pairs: List[Tuple[int, int]]
) -> List[Dict[str, Any]]:
    """
    Groups matched record pairs into connected component clusters.
    Returns list of clusters, each containing record details and a synthesized golden record.
    """
    record_map = {r["record_id"]: r for r in records}
    all_ids = list(record_map.keys())
    
    dsu = DisjointSetUnion(all_ids)
    for id1, id2 in matched_pairs:
        if id1 in record_map and id2 in record_map:
            dsu.union(id1, id2)
            
    # Group by root parent
    clusters_dict = defaultdict(list)
    for r_id in all_ids:
        root = dsu.find(r_id)
        clusters_dict[root].append(record_map[r_id])
        
    result_clusters = []
    cluster_idx = 1
    
    # Process only clusters with more than 1 record (actual duplicate groups)
    for root, member_records in clusters_dict.items():
        if len(member_records) > 1:
            golden_rec = create_golden_record(member_records, f"GOLDEN_{cluster_idx:04d}")
            result_clusters.append({
                "cluster_id": cluster_idx,
                "cluster_size": len(member_records),
                "member_ids": [r["record_id"] for r in member_records],
                "members": member_records,
                "golden_record": golden_rec,
                "status": "pending_review"  # pending_review, approved, rejected
            })
            cluster_idx += 1
            
    return result_clusters

def create_golden_record(
    records: List[Dict[str, Any]],
    golden_id: str
) -> Dict[str, Any]:
    """
    Create a single 'Survivor' or 'Golden' record from multiple duplicate records.
    Selection rules:
    - Name: Choose the most complete (longest) title-cased name without abbreviation.
    - Address: Choose the most detailed address string (longest non-empty).
    - City: Most frequent or cleanest city.
    - Phone: Most complete phone number (10 digits).
    """
    # Best name: prefer complete non-abbreviated name
    names = [r.get("name", "").strip() for r in records if r.get("name")]
    best_name = max(names, key=lambda n: (len(n), n.istitle())) if names else ""
    
    # Best address: prefer longest detailed address
    addrs = [r.get("address", r.get("addr", "")).strip() for r in records if r.get("address") or r.get("addr")]
    best_addr = max(addrs, key=len) if addrs else ""
    
    # Best city: prefer most common or titlecased
    cities = [r.get("city", "").strip() for r in records if r.get("city")]
    best_city = max(cities, key=lambda c: (len(c), c.istitle())) if cities else ""
    
    # Best phone: standard 10-digit phone
    phones = [re.sub(r"\D", "", str(r.get("phone", ""))) for r in records if r.get("phone")]
    best_phone = max(phones, key=len) if phones else ""
    if len(best_phone) > 10 and best_phone.startswith("91"):
        best_phone = best_phone[2:]
        
    return {
        "record_id": golden_id,
        "name": best_name.title() if best_name.isupper() or best_name.islower() else best_name,
        "address": best_addr,
        "city": best_city.title(),
        "phone": best_phone,
        "merged_from_count": len(records)
    }

def merge_and_export_cleaned_dataset(
    records: List[Dict[str, Any]],
    clusters: List[Dict[str, Any]],
    approved_cluster_ids: Set[int] = None
) -> List[Dict[str, Any]]:
    """
    Replaces merged duplicate records in the dataset with their corresponding golden record.
    Returns pristine de-duplicated dataset.
    """
    if approved_cluster_ids is None:
        # By default approve all clusters
        approved_cluster_ids = {c["cluster_id"] for c in clusters}
        
    merged_ids = set()
    golden_records = []
    
    for c in clusters:
        if c["cluster_id"] in approved_cluster_ids:
            merged_ids.update(c["member_ids"])
            golden_records.append(c["golden_record"])
            
    cleaned_records = []
    # Add non-duplicate records
    for r in records:
        if r["record_id"] not in merged_ids:
            cleaned_records.append({
                "record_id": str(r["record_id"]),
                "name": r.get("name", ""),
                "address": r.get("address", r.get("addr", "")),
                "city": r.get("city", ""),
                "phone": r.get("phone", ""),
                "is_golden_merged": False
            })
            
    # Add golden records
    for g in golden_records:
        cleaned_records.append({
            "record_id": str(g["record_id"]),
            "name": g["name"],
            "address": g["address"],
            "city": g["city"],
            "phone": g["phone"],
            "is_golden_merged": True
        })
        
    return cleaned_records
