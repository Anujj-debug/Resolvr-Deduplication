"""
Data Preprocessing & Standardization Module for Duplicate Record Detection.
Standardizes fields (case, whitespace, punctuation, abbreviations) to ensure fair similarity scoring.
"""

import re
import unicodedata
from typing import Dict, Any, Optional

# Common abbreviations dictionary for address and street normalization
ABBREVIATION_MAP = {
    r"\brd\b": "road",
    r"\brd\.\b": "road",
    r"\bst\b": "street",
    r"\bst\.\b": "street",
    r"\bave\b": "avenue",
    r"\bav\b": "avenue",
    r"\bmkt\b": "market",
    r"\bsec\b": "sector",
    r"\bapt\b": "apartment",
    r"\bapts\b": "apartments",
    r"\bflr\b": "floor",
    r"\bblvd\b": "boulevard",
    r"\bngr\b": "nagar",
    r"\bcol\b": "colony",
    r"\bpk\b": "park",
    r"\bhwy\b": "highway",
    r"\bdist\b": "district",
    r"\bext\b": "extension",
}

def clean_text(text: Optional[str]) -> str:
    """Normalize text by lowercasing, stripping punctuation, and trimming spaces."""
    if text is None or not isinstance(text, str):
        return ""
    
    # Normalize unicode (accents, special characters)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")
    
    # Lowercase
    text = text.lower().strip()
    
    # Standardize common abbreviations
    for pattern, replacement in ABBREVIATION_MAP.items():
        text = re.sub(pattern, replacement, text)
        
    # Remove excessive punctuation but preserve alphanumeric characters and spaces
    text = re.sub(r"[^\w\s]", " ", text)
    
    # Collapse multiple whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_phone(phone: Optional[str]) -> str:
    """Clean and normalize phone number by keeping digits only."""
    if phone is None:
        return ""
    digits = re.sub(r"\D", "", str(phone))
    # Strip leading country code if present (+91 or 91 with 12 digits, or leading 0 with 11 digits)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits

def soundex(name: str) -> str:
    """Compute Soundex code for phonetic matching and blocking."""
    name = re.sub(r"[^A-Za-z]", "", (name or "")).upper()
    if not name:
        return "Z000"
    
    mapping = {
        'B': '1', 'F': '1', 'P': '1', 'V': '1',
        'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
        'D': '3', 'T': '3',
        'L': '4',
        'M': '5', 'N': '5',
        'R': '6'
    }
    
    first = name[0]
    encoded = [first]
    prev_code = mapping.get(first, '0')
    
    for ch in name[1:]:
        code = mapping.get(ch, '0')
        if code != '0':
            if code != prev_code:
                encoded.append(code)
            prev_code = code
        else:
            prev_code = '0'
            
    code_str = "".join(encoded)
    code_str = (code_str + "0000")[:4]
    return code_str

def preprocess_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Standardize a single record dictionary."""
    cleaned = dict(record)
    cleaned["name_clean"] = clean_text(str(record.get("name", "")))
    cleaned["addr_clean"] = clean_text(str(record.get("address", record.get("addr", ""))))
    cleaned["city_clean"] = clean_text(str(record.get("city", "")))
    cleaned["phone_clean"] = clean_phone(str(record.get("phone", "")))
    
    # Soundex for blocking
    first_token = (cleaned["name_clean"].split() or [""])[0]
    cleaned["soundex_name"] = soundex(first_token)
    
    # Full concatenated text representation for holistic / TF-IDF comparison
    cleaned["full_text"] = f"{cleaned['name_clean']} {cleaned['addr_clean']} {cleaned['city_clean']} {cleaned['phone_clean']}".strip()
    return cleaned
