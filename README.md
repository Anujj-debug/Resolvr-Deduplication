# DODR: Detection of Duplicate Records Using Similarity-Based Techniques

> **Mini Project BCS554 &bull; 5th Semester**  
> **Supervisor:** Ms. Neha  
> **Team:** Armaan, Aryan Yadav, Nikhil Rathor, Apurv Verma, Anuj Kumar Pal

---

## Overview

**DODR** is an end-to-end duplicate record detection, record linkage, and entity resolution framework designed according to the specifications in the project presentation.

It provides:
- **Synthetic Noisy Data Generator**: 750 records with 150 injected realistic duplicates featuring typographical errors, case variations, standard abbreviations (Rd vs Road), spacing concatenation, and phone variations.
- **Multi-Pass Candidate Blocking**: Eliminates $O(N^2)$ comparisons by **92.64%** (from 280,875 pairs down to 20,678 candidates) while retaining **100.0% Pairs Completeness** (zero true duplicates lost).
- **5 Similarity Techniques**:
  1. Normalized Levenshtein Distance
  2. Jaro-Winkler Metric
  3. Jaccard Token Overlap
  4. TF-IDF Cosine Similarity over Character n-grams (F1: 1.00)
  5. Multi-Field Weighted Combination Model (Slide 9 formula: $0.4\text{JW}(name) + 0.3\text{TokenSort}(addr) + 0.2\text{Lev}(phone) + 0.1\text{JW}(city)$)
- **Fellegi-Sunter 3-Way Decision Model**: Match, Possible Match (Review), Non-Match.
- **Entity Resolution & Golden Record Merging**: Disjoint Set Union (DSU) clustering and survivor record synthesis.
- **Interactive Web Application**: Flask + responsive dashboard with KPIs, worked examples viewer (Slide 8), interactive threshold tuning, and CSV export.
- **Academic Project Documentation**: Both a comprehensive [PROJECT_GUIDE.md](PROJECT_GUIDE.md) and a compiled publication-quality [PROJECT_REPORT.pdf](PROJECT_REPORT.pdf).

---

## Quickstart (Zero Manual Work)

All dependencies (`pandas`, `scikit-learn`, `rapidfuzz`, `reportlab`, `flask`, `numpy`) are installed and ready.

### 1. Run the Complete Benchmark Suite
```powershell
python main.py benchmark
```

### 2. Launch the Web Application
```powershell
python main.py web
```
Open **`http://127.0.0.1:5000`** in your browser.

### 3. Run Pipeline via CLI
```powershell
python main.py run --technique weighted --t_high 0.79 --t_low 0.60
```

### 4. Re-compile the PDF Project Report
```powershell
python main.py report
```
Output: `PROJECT_REPORT.pdf`

---

## Benchmark Results (Slide 11 Reproduction)

| Technique | Best Threshold | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF Cosine (n-grams)** | **0.50** | **1.00** | **1.00** | **1.00** |
| **Weighted Fields Model** | **0.81** | **1.00** | **0.99** | **1.00** |
| **Levenshtein Distance** | **0.74** | **0.99** | **0.99** | **0.99** |
| **Jaccard (Word Tokens)** | **0.41** | **1.00** | **0.89** | **0.94** |
| **Jaro-Winkler** | **0.88** | **0.93** | **0.93** | **0.93** |

---

## Key Files
- [PROJECT_GUIDE.md](file:///c:/Users/ASUS/Desktop/DODR/PROJECT_GUIDE.md) &bull; Exhaustive Technical Guide & Formulas
- [PROJECT_REPORT.pdf](file:///c:/Users/ASUS/Desktop/DODR/PROJECT_REPORT.pdf) &bull; Publication-Ready Academic PDF Report
- [notebooks/duplicate_records_detection.ipynb](file:///c:/Users/ASUS/Desktop/DODR/notebooks/duplicate_records_detection.ipynb) &bull; Jupyter Notebook
- [data/records_750.csv](file:///c:/Users/ASUS/Desktop/DODR/data/records_750.csv) &bull; 750 Records Benchmark Dataset
