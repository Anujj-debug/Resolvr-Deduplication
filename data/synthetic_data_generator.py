"""
Synthetic Dataset Generator for Duplicate Records Detection.
Generates 750 records with 150 injected duplicates featuring realistic noise:
- Typographical errors (substitutions, insertions, deletions)
- Case discrepancies (UPPERCASE, lowercase, TitleCase)
- Standard abbreviations (Road -> Rd, Street -> St, Market -> Mkt)
- Whitespace variations (concatenated words, missing spaces)
- Word swapping in address fields
- First-name initial contractions (Deepak Tiwari -> D. Tiwdri)
- Phone formatting variations

Includes the exact worked examples from Slide 8.
"""

import os
import random
import re
import json
import pandas as pd
import numpy as np

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

FIRST_NAMES = [
    "Rahul", "Mohit", "Deepak", "Sanjay", "Priya", "Amit", "Pooja", "Rajesh",
    "Neha", "Vikram", "Ananya", "Suresh", "Kavita", "Rohan", "Sunita", "Alok",
    "Divya", "Manish", "Swati", "Gaurav", "Preeti", "Arun", "Shweta", "Naveen",
    "Meenakshi", "Karan", "Rashmi", "Vikas", "Tanvi", "Sachin", "Sneha", "Ashok",
    "Bhavna", "Ravi", "Jyoti", "Sunil", "Anjali", "Harish", "Ritu", "Manoj",
    "Suman", "Ajay", "Rekha", "Dinesh", "Kiran", "Vinod", "Geeta", "Pankaj",
    "Usha", "Pradeep", "Asha", "Hemant", "Komal", "Satish", "Vandana", "Mahesh"
]

LAST_NAMES = [
    "Saxena", "Dubey", "Tiwari", "Yadav", "Sharma", "Verma", "Kumar", "Singh",
    "Malhotra", "Joshi", "Patel", "Rao", "Gupta", "Mishra", "Agarwal", "Bansal",
    "Chauhan", "Pandey", "Pandit", "Tripathi", "Shukla", "Bhatia", "Kapoor",
    "Chopra", "Mehta", "Shah", "Reddy", "Nair", "Iyer", "Pillai", "Das", "Sen"
]

STREETS = [
    "Gandhi Road", "Market Road", "Park Road", "Civil Road", "Canal Road",
    "Nehru Road", "Station Road", "Temple Road", "College Road", "Mall Road",
    "Church Road", "Subhash Marg", "Ring Road", "MG Road", "Brigade Road",
    "Connaught Place", "Lajpat Nagar", "Karol Bagh", "Model Town", "Civil Lines"
]

CITIES = [
    "Delhi", "Meerut", "Lucknow", "Ghaziabad", "Noida",
    "Mumbai", "Kanpur", "Jaipur", "Pune", "Bengaluru"
]

def apply_typo(text: str, intensity: int = 1) -> str:
    """Introduce subtle character substitutions or deletions."""
    if len(text) <= 3:
        return text
    chars = list(text)
    typo_map = {
        'a': 'o', 'e': 'i', 'i': 'e', 'o': 'a', 'u': 'v',
        'c': 'k', 'k': 'c', 'm': 'n', 'n': 'm', 'd': 't', 't': 'd'
    }
    for _ in range(intensity):
        pos = random.randint(1, len(chars) - 2)
        c = chars[pos].lower()
        if c in typo_map and random.random() < 0.7:
            replacement = typo_map[c]
            chars[pos] = replacement.upper() if chars[pos].isupper() else replacement
        elif random.random() < 0.5:
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    return "".join(chars)

def apply_abbreviation(address: str) -> str:
    """Substitute words with common short forms."""
    subs = [
        (r"\bRoad\b", "Rd"),
        (r"\bStreet\b", "St"),
        (r"\bMarket\b", "Mkt"),
        (r"\bSector\b", "Sec"),
        (r"\bNagar\b", "Ngr"),
        (r"\bApartment\b", "Apt"),
    ]
    for pattern, rep in subs:
        if re.search(pattern, address, re.IGNORECASE):
            return re.sub(pattern, rep, address, flags=re.IGNORECASE)
    return address

def create_duplicate_record(base: dict, new_id: int) -> dict:
    """Create a noisy duplicate of a base record."""
    dup = dict(base)
    dup["record_id"] = new_id
    dup["is_duplicate"] = True
    
    choice = random.randint(1, 6)
    
    # 1. Typo + Abbreviation
    if choice == 1:
        dup["name"] = apply_typo(base["name"], intensity=1)
        dup["address"] = apply_abbreviation(base["address"])
        if random.random() < 0.2:
            dup["city"] = apply_typo(base["city"], intensity=1)
            
    # 2. Case transformation + Spacing
    elif choice == 2:
        if random.random() < 0.5:
            dup["name"] = base["name"].upper()
        else:
            dup["name"] = base["name"].replace(" ", "")
        dup["address"] = apply_abbreviation(base["address"]).replace(" ", "")
        
    # 3. Initial for first name + typo
    elif choice == 3:
        parts = base["name"].split()
        if len(parts) >= 2:
            dup["name"] = f"{parts[0][0]}. {apply_typo(parts[1], intensity=1)}"
        dup["address"] = apply_abbreviation(base["address"])
        
    # 4. Swapped words in address
    elif choice == 4:
        addr_parts = base["address"].split()
        if len(addr_parts) >= 3:
            random.shuffle(addr_parts)
            dup["address"] = " ".join(addr_parts)
        dup["name"] = apply_typo(base["name"], intensity=1)
            
    # 5. Missing spacing / concatenated tokens
    elif choice == 5:
        dup["name"] = base["name"].replace(" ", "")
        dup["address"] = apply_abbreviation(base["address"])
        if random.random() < 0.5:
            dup["phone"] = f"{base['phone'][:5]}-{base['phone'][5:]}"
            
    # 6. Combined noise
    else:
        dup["name"] = apply_typo(base["name"], intensity=1)
        dup["address"] = apply_abbreviation(base["address"])
        if random.random() < 0.2:
            dup["city"] = apply_typo(base["city"], intensity=1)
            
    return dup

def generate_dataset(output_dir: str = "data"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Inject Slide 8 worked examples explicitly
    worked_base = [
        {"name": "Rahul Saxena", "address": "11 Gandhi Road", "city": "Delhi", "phone": "9810112233"},
        {"name": "Mohit Dubey", "address": "214 Market Road", "city": "Meerut", "phone": "9820334455"},
        {"name": "Deepak Tiwari", "address": "190 Park Road", "city": "Delhi", "phone": "9830556677"},
        {"name": "Sanjay Yadav", "address": "215 Civil Road", "city": "Lucknow", "phone": "9840778899"},
        {"name": "Deepak Yadav", "address": "102 Canal Road", "city": "Ghaziabad", "phone": "9850991122"},
        {"name": "Priya Tiwari", "address": "108 Nehru Road", "city": "Delhi", "phone": "9860113344"},
    ]
    
    worked_dups = [
        {"name": "RahulSaxena", "address": "11 Gandhi Rd", "city": "Delhi", "phone": "9810112233"},
        {"name": "MOHIA DUBEY", "address": "214 MarkettRd", "city": "Meerut", "phone": "9820334455"},
        {"name": "D. Tiwdri", "address": "190 Park Road", "city": "Delhi", "phone": "9830556677"},
        {"name": "Sanjay Yadav", "address": "215 Cviil Rd", "city": "Lucknoow", "phone": "9840778899"},
    ]
    
    base_records = []
    for i, w in enumerate(worked_base):
        rec_id = i + 1
        base_records.append({
            "record_id": rec_id,
            "name": w["name"],
            "address": w["address"],
            "city": w["city"],
            "phone": w["phone"],
            "original_entity_id": rec_id,
            "is_duplicate": False
        })
        
    # Generate remaining base records with realistic phone numbers
    mobile_prefixes = ["9810", "9820", "9830", "9840", "9850", "9860", "9870", "9880", "9890", "9910", "9920", "9930", "9711", "9712", "9713", "9714", "9715", "9716", "9717", "9718"]
    for i in range(len(worked_base) + 1, 601):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        num = random.randint(10, 999)
        street = random.choice(STREETS)
        city = random.choice(CITIES)
        prefix = random.choice(mobile_prefixes)
        suffix = random.randint(100000, 999999)
        phone = f"{prefix}{suffix}"
        base_records.append({
            "record_id": i,
            "name": f"{first} {last}",
            "address": f"{num} {street}",
            "city": city,
            "phone": phone,
            "original_entity_id": i,
            "is_duplicate": False
        })
        
    dup_records = []
    ground_truth_pairs = []
    
    for idx, d in enumerate(worked_dups):
        dup_id = 601 + idx
        base_id = idx + 1
        dup_records.append({
            "record_id": dup_id,
            "name": d["name"],
            "address": d["address"],
            "city": d["city"],
            "phone": d["phone"],
            "original_entity_id": base_id,
            "is_duplicate": True
        })
        ground_truth_pairs.append({
            "id_a": base_id,
            "id_b": dup_id,
            "is_duplicate": 1
        })
        
    candidate_base_ids = list(range(7, 601))
    random.shuffle(candidate_base_ids)
    selected_base_ids = candidate_base_ids[:146]
    
    for idx, base_id in enumerate(selected_base_ids):
        dup_id = 605 + idx
        base_rec = base_records[base_id - 1]
        dup_rec = create_duplicate_record(base_rec, dup_id)
        dup_records.append(dup_rec)
        ground_truth_pairs.append({
            "id_a": min(base_id, dup_id),
            "id_b": max(base_id, dup_id),
            "is_duplicate": 1
        })
        
    all_records = base_records + dup_records
    
    df_records = pd.DataFrame(all_records)
    records_csv = os.path.join(output_dir, "records_750.csv")
    df_records.to_csv(records_csv, index=False)
    
    df_truth = pd.DataFrame(ground_truth_pairs)
    truth_csv = os.path.join(output_dir, "ground_truth_pairs.csv")
    df_truth.to_csv(truth_csv, index=False)
    
    worked_examples_data = [
        {
            "example_no": 1,
            "description": "Rahul Saxena (Typo & Abbreviation)",
            "rec_a": base_records[0],
            "rec_b": dup_records[0],
            "is_duplicate": True
        },
        {
            "example_no": 2,
            "description": "Mohit Dubey (Case & Spacing & Typo)",
            "rec_a": base_records[1],
            "rec_b": dup_records[1],
            "is_duplicate": True
        },
        {
            "example_no": 3,
            "description": "Deepak Tiwari (Initial & Typo)",
            "rec_a": base_records[2],
            "rec_b": dup_records[2],
            "is_duplicate": True
        },
        {
            "example_no": 4,
            "description": "Sanjay Yadav (Typo in address & city)",
            "rec_a": base_records[3],
            "rec_b": dup_records[3],
            "is_duplicate": True
        },
        {
            "example_no": 5,
            "description": "Deepak Yadav vs Priya Tiwari (Non-Match Negative Pair)",
            "rec_a": base_records[4],
            "rec_b": base_records[5],
            "is_duplicate": False
        }
    ]
    with open(os.path.join(output_dir, "worked_examples.json"), "w") as f:
        json.dump(worked_examples_data, f, indent=2)
        
    print(f"Dataset generated: {len(all_records)} records, {len(ground_truth_pairs)} true duplicate pairs.")
    return records_csv, truth_csv

if __name__ == "__main__":
    generate_dataset()
