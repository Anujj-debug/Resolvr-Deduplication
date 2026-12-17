# Detection of Duplicate Records Using Similarity-Based Techniques
## Approximate Matching for Data Cleaning and Record Linkage
**Mini Project BCS554 &bull; 5th Semester**  
**Supervisor:** Ms. Neha  
**Students:**  
1. Armaan (Roll No: 2400320100270)  
2. Aryan Yadav (Roll No: 2400320100296)  
3. Nikhil Rathor (Roll No: 2400320310116)  
4. Apurv Verma (Roll No: 2400320100266)  
5. Anuj Kumar Pal (Roll No: 2400320100242)  

---

## Executive Summary & Technical Blueprint

This document details the technologies, algorithms, mathematical formulations, blocking mechanisms, decision rules, experimental benchmarks, and execution procedures for the **Duplicate Record Detection (DODR)** system.

The system addresses the challenge of identifying duplicate entity records across databases where simple exact matching (`SQL DISTINCT` or hashing) fails due to typographical errors, abbreviations, missing spaces, reordered words, initialisms, and formatting anomalies.

---

## 1. System Architecture & End-to-End Pipeline

```
+-------------------------------------------------------------------------+
|                              INPUT DATA                                 |
|            (Synthetic / Real Tabular Records: Name, Addr, City, Phone)   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                  STAGE 1: PREPROCESSING & NORMALIZATION                 |
|  * Case folding (lowercase)        * Unicode normalization (NFKD)       |
|  * Abbreviation dictionary mapping  * Whitespace / punctuation cleanup  |
|  * Phone digit canonicalization    * Phonetic Soundex encoding          |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                   STAGE 2: MULTI-PASS CANDIDATE BLOCKING                |
|  Discards obviously non-matching pairs without O(N^2) brute-force.      |
|  * Pass 1: Soundex of first name                                        |
|  * Pass 2: Normalized Phone Prefix (first 6 digits)                     |
|  * Pass 3: Address Street Token                                         |
|  * Pass 4: City + Name Initial Key                                      |
|  Reduction: 280,875 pairs -> 20,678 pairs (92.64% reduction, 100% PC)  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                   STAGE 3: SIMILARITY METRIC COMPUTATION                |
|  Evaluates pairs across 5 similarity techniques:                        |
|  1. Levenshtein Normalized Distance                                     |
|  2. Jaro-Winkler Metric (Prefix bonus)                                  |
|  3. Jaccard Token Overlap                                               |
|  4. TF-IDF Cosine Similarity over Character n-grams (2-4 n-grams)       |
|  5. Multi-Field Weighted Combination Model (Slide 9 formula)            |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|              STAGE 4: FELLEGI-SUNTER 3-WAY DECISION MODEL               |
|  * Score >= T_HIGH           ==> MATCH (Automatic Duplicate)            |
|  * T_LOW <= Score < T_HIGH   ==> POSSIBLE MATCH (Flagged for Review)    |
|  * Score < T_LOW             ==> NON-MATCH (Distinct Entities)          |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|              STAGE 5: ENTITY RESOLUTION & GOLDEN RECORD MERGING         |
|  * Disjoint Set Union (DSU) graph clustering of connected components    |
|  * Survivor / Golden Record synthesis (best value per attribute)        |
|  * Export de-duplicated pristine CSV dataset                            |
+-------------------------------------------------------------------------+
```

---

## 2. Mathematical Formulations of Algorithms Used

### 2.1 Normalized Levenshtein Similarity
The Levenshtein distance $d_{Lev}(s_1, s_2)$ counts the minimum number of single-character edits (insertions, deletions, or substitutions) needed to transform string $s_1$ into $s_2$.

$$\text{Sim}_{Lev}(s_1, s_2) = 1 - \frac{d_{Lev}(s_1, s_2)}{\max(|s_1|, |s_2|)}$$

* **Characteristics:** Extremely robust to single typographical keystroke slips; normalized between $0.0$ and $1.0$.

---

### 2.2 Jaro-Winkler Similarity
Designed specifically for person names by Winkler (1990) building upon Jaro (1989). Given matching characters $m$ within window $\lfloor \frac{\max(|s_1|, |s_2|)}{2} \rfloor - 1$ and transpositions $t$:

$$\text{Sim}_{Jaro}(s_1, s_2) = \frac{1}{3} \left( \frac{m}{|s_1|} + \frac{m}{|s_2|} + \frac{m - t}{m} \right)$$

The Winkler modification boosts strings sharing a common prefix of length $\ell$ (up to 4 characters), scaled by constant $p = 0.1$:

$$\text{Sim}_{JW}(s_1, s_2) = \text{Sim}_{Jaro} + \ell \cdot p \cdot (1 - \text{Sim}_{Jaro})$$

* **Characteristics:** Heavily weights common beginnings of names (e.g., "Rahul Saxena" vs "RahulSaxena").

---

### 2.3 Jaccard Token-Based Similarity
Measures word token set intersection over union:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

* **Characteristics:** Invariant to word reordering ("Market Road" vs "Road Market"). However, a single typographical error in a word causes the entire token to miss the intersection.

---

### 2.4 TF-IDF Cosine Similarity over Character n-Grams
Transforms string representations into sparse TF-IDF term vectors $\mathbf{u}, \mathbf{v}$ over character n-grams (sub-tokens of length 2 to 4 including word boundary markers):

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left( \ln \frac{1 + |D|}{1 + \text{DF}(t, D)} + 1 \right)$$

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

* **Characteristics:** Extremely resilient to severe typographical errors, partial words, missing spaces, and abbreviation contractions simultaneously, because sub-character n-grams overlap heavily even when words are altered.

---

### 2.5 Multi-Field Weighted Combination Model (Slide 9)
In structured databases, different fields carry different discriminatory power. The system combines field-specific metrics into a unified weighted score:

$$\text{Score}(r_1, r_2) = 0.4 \cdot \text{JW}(r_1.name, r_2.name) + 0.3 \cdot \text{TokenSort}(r_1.addr, r_2.addr) + 0.2 \cdot \text{Lev}(r_1.phone, r_2.phone) + 0.1 \cdot \text{JW}(r_1.city, r_2.city)$$

* **Name Weight ($0.4$):** Evaluated with Jaro-Winkler to reward name prefixes.
* **Address Weight ($0.3$):** Evaluated with Token Sort Ratio to tolerate word shuffling and abbreviations.
* **Phone Weight ($0.2$):** Evaluated with Levenshtein to accommodate minor digit typos or formatting differences.
* **City Weight ($0.1$):** Evaluated with Jaro-Winkler for minor city name misspellings.

---

## 3. Candidate Blocking Mathematics

In a dataset of $N$ records, the brute-force search space requires:

$$\text{Total Comparisons} = \binom{N}{2} = \frac{N(N - 1)}{2}$$

For $N = 750$, $\frac{750 \times 749}{2} = 280,875$ pairwise comparisons.

Multi-pass blocking partitions records across orthogonal keys. If a pair shares **at least one** key, it is placed in the candidate set $\mathcal{C}$.

* **Reduction Ratio (RR):**
  $$\text{RR} = 1 - \frac{|\mathcal{C}|}{\binom{N}{2}} = 1 - \frac{20,678}{280,875} = 92.64\%$$

* **Pairs Completeness (PC / Recall of Blocking):**
  $$\text{PC} = \frac{|\mathcal{C} \cap \mathcal{M}|}{|\mathcal{M}|} = \frac{150}{150} = 100.0\%$$
  where $\mathcal{M}$ is the ground truth duplicate pair set. Zero true duplicates are discarded.

---

## 4. Evaluation Metrics & Benchmark Results (Slide 11 Reproduction)

### 4.1 Evaluation Formulas
Given True Positives ($TP$), False Positives ($FP$), and False Negatives ($FN$):

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1\text{-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 4.2 Benchmark Table (750 Records, 150 True Duplicates)

| Technique | Best Threshold | Precision | Recall | F1-Score | Performance Analysis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TF-IDF Cosine (n-grams)** | **0.50** | **1.00** | **1.00** | **1.00** | Flawless separation across typos, spacing & abbreviations |
| **Weighted Fields Model** | **0.81** | **1.00** | **0.99** | **1.00** | Optimal domain balance across Name, Address, Phone, City |
| **Levenshtein Distance** | **0.74** | **0.99** | **0.99** | **0.99** | Strong edit-distance tolerance across character slips |
| **Jaccard (Word Tokens)** | **0.41** | **1.00** | **0.89** | **0.94** | Penalized when typos corrupt complete word tokens |
| **Jaro-Winkler** | **0.88** | **0.93** | **0.93** | **0.93** | Good prefix metric; initial abbreviations lower score |

---

## 5. Slide 8 Worked Examples Verification

| # | Record A | Record B | Lev. | JW | Jaccard | Weighted | Ground Truth |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| 1 | Rahul Saxena, 11 Gandhi Road, Delhi | RahulSaxena, 11 Gandhi Rd, Delhi | 0.93 | 0.93 | 0.44 | 0.96 | **Duplicate (Match)** |
| 2 | Mohit Dubey, 214 Market Road, Meerut | MOHIA DUBEY, 214 MarkettRd, Meerut | 0.91 | 0.97 | 0.44 | 0.94 | **Duplicate (Match)** |
| 3 | Deepak Tiwari, 190 Park Road, Delhi | D. Tiwdri, 190 Park Road, Delhi | 0.86 | 0.87 | 0.56 | 0.91 | **Duplicate (Match)** |
| 4 | Sanjay Yadav, 215 Civil Road, Lucknow | Sanjay Yadav, 215 Cviil Rd, Lucknoow | 0.89 | 0.97 | 0.40 | 0.95 | **Duplicate (Match)** |
| 5 | Deepak Yadav, 102 Canal Road, Ghaziabad | Priya Tiwari, 108 Nehru Road, Delhi | 0.40 | 0.67 | 0.08 | 0.24 | **Distinct (Non-Match)** |

---

## 6. Project File Structure

```
c:\Users\ASUS\Desktop\DODR\
├── data/
│   ├── records_750.csv             # 750 records dataset (600 base + 150 injected duplicates)
│   ├── ground_truth_pairs.csv      # Known true duplicate pair labels
│   ├── worked_examples.json        # Exact Slide 8 worked examples
│   └── synthetic_data_generator.py # Deterministic noisy data synthesis script
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── preprocessing.py            # Text normalization, abbreviation expansion, soundex
│   ├── blocking.py                 # Multi-pass candidate pair generator
│   ├── similarity.py               # Levenshtein, JW, Jaccard, TF-IDF cosine, Weighted
│   ├── classifier.py               # Fellegi-Sunter 3-way classifier & threshold optimization
│   ├── merging.py                  # DSU clustering & Golden record synthesis
│   └── pipeline.py                 # Unified end-to-end execution pipeline
├── evaluation/
│   ├── benchmark.py                # Benchmark runner matching Slide 11
│   └── benchmark_results.json      # Cached benchmark evaluation output
├── web/
│   ├── app.py                      # Flask backend API
│   ├── templates/
│   │   └── index.html              # Responsive single-page dashboard
│   └── static/
│       ├── style.css               # Clean styling
│       └── app.js                  # Interactive client logic & Chart.js integration
├── notebooks/
│   ├── duplicate_records_detection.ipynb # Step-by-step experiment notebook
│   └── generate_notebook.py        # Notebook generation utility
├── main.py                         # Unified CLI entrypoint
├── generate_report_pdf.py          # ReportLab PDF compiler
├── PROJECT_REPORT.pdf              # Generated publication-quality PDF report
├── PROJECT_GUIDE.md                # Comprehensive technical documentation
└── README.md                       # Quickstart instructions
```

---

## 7. How to Run the Project (Zero Manual Intervention)

### 7.1 Execute Comprehensive Benchmark
```powershell
python main.py benchmark
```

### 7.2 Launch the Interactive Web Application
```powershell
python main.py web
```
Then open your browser at: **`http://127.0.0.1:5000`**

### 7.3 Run Full Pipeline in CLI Mode
```powershell
python main.py run --technique weighted --t_high 0.79 --t_low 0.60
```

### 7.4 Regenerate the Publication-Ready PDF Report
```powershell
python main.py report
```
Output: `PROJECT_REPORT.pdf`

---

## 8. Academic References

1. **A. K. Elmagarmid, P. G. Ipeirotis, and V. S. Verykios**, "Duplicate record detection: A survey," *IEEE Trans. Knowl. Data Eng.*, vol. 19, no. 1, pp. 1–16, 2007.
2. **I. P. Fellegi and A. B. Sunter**, "A theory for record linkage," *J. Amer. Statist. Assoc.*, vol. 64, no. 328, pp. 1183–1210, 1969.
3. **V. I. Levenshtein**, "Binary codes capable of correcting deletions, insertions and reversals," *Soviet Physics Doklady*, vol. 10, no. 8, pp. 707–710, 1966.
4. **W. E. Winkler**, "String comparator metrics and enhanced decision rules in the Fellegi-Sunter model of record linkage," in *Proc. Section on Survey Research Methods*, Amer. Statist. Assoc., 1990, pp. 354–359.
5. **P. Christen**, *Data Matching: Concepts and Techniques for Record Linkage, Entity Resolution, and Duplicate Detection*. Berlin, Germany: Springer, 2012.
6. **M. A. Hernández and S. J. Stolfo**, "The merge/purge problem for large databases," in *Proc. ACM SIGMOD Int. Conf. Manage. Data*, 1995, pp. 127–138.
7. **A. Z. Broder**, "On the resemblance and containment of documents," in *Proc. Compression and Complexity of Sequences (SEQUENCES)*, IEEE, 1997, pp. 21–29.
