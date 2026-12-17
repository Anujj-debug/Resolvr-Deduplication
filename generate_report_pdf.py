"""
Academic PDF Project Report Generator for DODR.
Builds a publication-quality multi-page PDF project report using ReportLab.
"""

import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        
        # Header (pages after title page)
        if self._pageNumber > 1:
            self.drawString(54, 750, "BCS554 Mini Project | Detection of Duplicate Records Using Similarity-Based Techniques")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
            
        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_text)
        self.drawString(54, 36, "Confidential & Academic - BCS554 / 5th Semester")
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()

def generate_pdf_report(output_filename: str = "PROJECT_REPORT.pdf"):
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0284c7"),
        spaceAfter=15
    )
    
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
        spaceAfter=6
    )
    
    body_bold = ParagraphStyle(
        "Body_Bold",
        parent=body_style,
        fontName="Helvetica-Bold"
    )

    code_style = ParagraphStyle(
        "CodeStyle",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#0f172a")
    )

    story = []
    
    # Title Banner
    story.append(Paragraph("DETECTION OF DUPLICATE RECORDS USING SIMILARITY-BASED TECHNIQUES", title_style))
    story.append(Paragraph("Approximate Matching for Data Cleaning and Record Linkage", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0284c7"), spaceAfter=12))
    
    # Project Metadata Box
    meta_data = [
        [
            Paragraph("<b>Course:</b> Mini Project BCS554 (5th Semester)", body_style),
            Paragraph("<b>Supervisor:</b> Ms. Neha", body_style)
        ],
        [
            Paragraph("<b>Student Team Members:</b><br/>"
                      "1. Armaan (Roll No: 2400320100270)<br/>"
                      "2. Aryan Yadav (Roll No: 2400320100296)<br/>"
                      "3. Nikhil Rathor (Roll No: 2400320310116)<br/>"
                      "4. Apurv Verma (Roll No: 2400320100266)<br/>"
                      "5. Anuj Kumar Pal (Roll No: 2400320100242)", body_style),
            Paragraph("<b>Core Technologies:</b><br/>"
                      "&bull; Python 3, Pandas, NumPy, Scikit-learn<br/>"
                      "&bull; RapidFuzz (C++ accelerated edit distance)<br/>"
                      "&bull; Multi-Pass Candidate Blocking<br/>"
                      "&bull; Fellegi-Sunter 3-Way Decision Model<br/>"
                      "&bull; Flask Interactive Review Dashboard", body_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[250, 254])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))
    
    # 1. Abstract
    story.append(Paragraph("1. Abstract", h1_style))
    abstract_text = (
        "Real-world databases routinely accumulate duplicate records representing identical physical entities. "
        "These duplicates stem from human typographical errors, non-standardized abbreviations (e.g., 'Rd' vs. 'Road'), "
        "interchanged tokens, formatting disparities, and heterogeneous database mergers. Exact-match techniques (such as "
        "SQL DISTINCT) fail because syntactically dissimilar records represent identical semantic entities. "
        "This project implements a comprehensive approximate matching pipeline combining multi-pass candidate blocking, "
        "five distinct similarity measures (Levenshtein Distance, Jaro-Winkler, Jaccard Token Overlap, TF-IDF Cosine "
        "character n-grams, and a Multi-Field Weighted Combination), and the Fellegi-Sunter 3-way decision rule "
        "(Match, Possible Match / Review, Non-Match). On a synthetic benchmark of 750 records with 150 injected duplicates, "
        "multi-pass blocking eliminated <b>92.64%</b> of the 280,875 brute-force comparisons while maintaining <b>100% pairs "
        "completeness</b>. Character n-gram TF-IDF cosine similarity and weighted scoring achieved an optimal F1-score of <b>1.00</b>."
    )
    story.append(Paragraph(abstract_text, body_style))
    story.append(Spacer(1, 8))
    
    # 2. Objective & Scope
    story.append(Paragraph("2. Objectives & Problem Scope", h1_style))
    obj_text = (
        "The primary objective is to reliably detect and report duplicate records within structured tabular databases "
        "(containing names, street addresses, cities, and phone numbers) without manual row-by-row inspection. "
        "The system enforces non-destructive data cleaning: suspicious records are clustered and flagged for review rather "
        "than automatically deleted. The pipeline supports configurable decision thresholds to balance precision versus recall."
    )
    story.append(Paragraph(obj_text, body_style))
    story.append(Spacer(1, 8))
    
    # 3. Methodology & System Architecture
    story.append(Paragraph("3. System Architecture & Methodology", h1_style))
    method_text = (
        "The deduplication pipeline operates across five sequential stages:<br/>"
        "<b>Step 1: Data Preprocessing & Standardization</b> &ndash; Converts text to lowercase, strips accents via unicode "
        "normalization, expands common address abbreviations (e.g., 'st' &rarr; 'street', 'rd' &rarr; 'road', 'mkt' &rarr; 'market'), "
        "and strips non-alphanumeric punctuation.<br/>"
        "<b>Step 2: Multi-Pass Candidate Blocking</b> &ndash; Partitions records across orthogonal keys (Name Soundex, Phone "
        "Prefix, Street Token, and City-Initial) to bypass $O(N^2)$ brute-force comparisons.<br/>"
        "<b>Step 3: Similarity Metric Computation</b> &ndash; Computes edit-based, prefix-based, token-based, and vector space "
        "similarity scores for all retained candidate pairs.<br/>"
        "<b>Step 4: Fellegi-Sunter 3-Way Classification</b> &ndash; Partitions candidate pairs into Matches ($S \\ge T_{high}$), "
        "Possible Matches flagged for human audit ($T_{low} \\le S < T_{high}$), and Non-Matches ($S < T_{low}$).<br/>"
        "<b>Step 5: Entity Resolution & Golden Record Merging</b> &ndash; Groups matched pairs into connected component clusters "
        "using Disjoint Set Union (DSU) and generates pristine survivor records."
    )
    story.append(Paragraph(method_text, body_style))
    story.append(Spacer(1, 10))

    # Page Break for Technical Details
    story.append(PageBreak())
    
    # 4. Mathematical Formulations
    story.append(Paragraph("4. Mathematical Formulations of Similarity Techniques", h1_style))
    
    math_data = [
        [
            Paragraph("<b>Technique</b>", body_bold),
            Paragraph("<b>Mathematical Formulation</b>", body_bold),
            Paragraph("<b>Strengths / Characteristics</b>", body_bold)
        ],
        [
            Paragraph("<b>Normalized Levenshtein</b>", body_style),
            Paragraph("$$Sim_{Lev}(s_1, s_2) = 1 - \\frac{d_{Lev}(s_1, s_2)}{\\max(|s_1|, |s_2|)}$$", code_style),
            Paragraph("Captures character insertions, deletions, and replacements. High accuracy on single typos.", body_style)
        ],
        [
            Paragraph("<b>Jaro-Winkler</b>", body_style),
            Paragraph("$$Sim_{JW} = Sim_{Jaro} + \\ell \\cdot p \\cdot (1 - Sim_{Jaro})$$", code_style),
            Paragraph("Grants favorable bonus $\\ell \\cdot p$ for shared common prefixes. Optimal for person names.", body_style)
        ],
        [
            Paragraph("<b>Jaccard (Tokens)</b>", body_style),
            Paragraph("$$J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$$", code_style),
            Paragraph("Invariant to word reordering. Operates on set of whitespace-delimited word tokens.", body_style)
        ],
        [
            Paragraph("<b>TF-IDF Cosine (n-grams)</b>", body_style),
            Paragraph("$$\\cos(\\mathbf{u}, \\mathbf{v}) = \\frac{\\mathbf{u} \\cdot \\mathbf{v}}{\\|\\mathbf{u}\\| \\|\\mathbf{v}\\|}$$", code_style),
            Paragraph("Vectorized character 2-to-4 n-grams. Highly robust to severe typos and concatenated tokens.", body_style)
        ],
        [
            Paragraph("<b>Multi-Field Weighted Model</b>", body_style),
            Paragraph("$$S = 0.4 JW(name) + 0.3 TokenSort(addr) + 0.2 Lev(phone) + 0.1 JW(city)$$", code_style),
            Paragraph("Core presentation formula (Slide 9). Combines orthogonal domain strengths per field.", body_style)
        ]
    ]
    math_table = Table(math_data, colWidths=[110, 204, 190])
    math_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(math_table)
    story.append(Spacer(1, 12))

    # 5. Worked Examples (Slide 8)
    story.append(Paragraph("5. Worked Examples Analysis (Slide 8 Verification)", h1_style))
    story.append(Paragraph(
        "Below are the exact benchmark pairs evaluated during the worked example demonstration:", body_style
    ))
    
    ex_data = [
        [
            Paragraph("<b>#</b>", body_bold),
            Paragraph("<b>Record A</b>", body_bold),
            Paragraph("<b>Record B</b>", body_bold),
            Paragraph("<b>Lev</b>", body_bold),
            Paragraph("<b>JW</b>", body_bold),
            Paragraph("<b>Jacc</b>", body_bold),
            Paragraph("<b>W-Score</b>", body_bold),
            Paragraph("<b>Nature</b>", body_bold)
        ],
        [
            Paragraph("1", body_style),
            Paragraph("Rahul Saxena, 11 Gandhi Road, Delhi", body_style),
            Paragraph("RahulSaxena, 11 Gandhi Rd, Delhi", body_style),
            Paragraph("0.93", body_style),
            Paragraph("0.93", body_style),
            Paragraph("0.44", body_style),
            Paragraph("0.96", body_style),
            Paragraph("Duplicate (Typo/Abbr)", body_style)
        ],
        [
            Paragraph("2", body_style),
            Paragraph("Mohit Dubey, 214 Market Road, Meerut", body_style),
            Paragraph("MOHIA DUBEY, 214 MarkettRd, Meerut", body_style),
            Paragraph("0.91", body_style),
            Paragraph("0.97", body_style),
            Paragraph("0.44", body_style),
            Paragraph("0.94", body_style),
            Paragraph("Duplicate (Case/Spacing)", body_style)
        ],
        [
            Paragraph("3", body_style),
            Paragraph("Deepak Tiwari, 190 Park Road, Delhi", body_style),
            Paragraph("D. Tiwdri, 190 Park Road, Delhi", body_style),
            Paragraph("0.86", body_style),
            Paragraph("0.87", body_style),
            Paragraph("0.56", body_style),
            Paragraph("0.91", body_style),
            Paragraph("Duplicate (Initial/Typo)", body_style)
        ],
        [
            Paragraph("4", body_style),
            Paragraph("Sanjay Yadav, 215 Civil Road, Lucknow", body_style),
            Paragraph("Sanjay Yadav, 215 Cviil Rd, Lucknoow", body_style),
            Paragraph("0.89", body_style),
            Paragraph("0.97", body_style),
            Paragraph("0.40", body_style),
            Paragraph("0.95", body_style),
            Paragraph("Duplicate (Addr/City Typo)", body_style)
        ],
        [
            Paragraph("5", body_style),
            Paragraph("Deepak Yadav, 102 Canal Road, Ghaziabad", body_style),
            Paragraph("Priya Tiwari, 108 Nehru Road, Delhi", body_style),
            Paragraph("0.40", body_style),
            Paragraph("0.67", body_style),
            Paragraph("0.08", body_style),
            Paragraph("0.24", body_style),
            Paragraph("<b>Non-Match (Distinct)</b>", body_style)
        ]
    ]
    ex_table = Table(ex_data, colWidths=[15, 145, 145, 30, 30, 32, 45, 62])
    ex_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 4),
        ('BACKGROUND', (0, 5), (-1, 5), colors.HexColor("#fee2e2")),
    ]))
    story.append(ex_table)
    story.append(Spacer(1, 10))

    # Page Break for Results & Discussion
    story.append(PageBreak())

    # 6. Experimental Results (Slide 11)
    story.append(Paragraph("6. Experimental Benchmark Results (Slide 11 Reproduction)", h1_style))
    story.append(Paragraph(
        "<b>Dataset Parameters:</b> 750 Total Records (600 base entities, 150 injected synthetic duplicates).<br/>"
        "<b>Blocking Evaluation:</b> Search space cut from <b>280,875</b> to <b>20,678</b> candidate comparisons "
        "(<b>92.64% reduction</b>) with <b>100.0% Pairs Completeness</b> (zero true duplicate loss).", body_style
    ))
    story.append(Spacer(1, 6))

    res_data = [
        [
            Paragraph("<b>Technique</b>", body_bold),
            Paragraph("<b>Best Threshold</b>", body_bold),
            Paragraph("<b>Precision</b>", body_bold),
            Paragraph("<b>Recall</b>", body_bold),
            Paragraph("<b>F1-Score</b>", body_bold),
            Paragraph("<b>Ranking & Assessment</b>", body_bold)
        ],
        [
            Paragraph("<b>TF-IDF Cosine (n-grams)</b>", body_style),
            Paragraph("0.50", body_style),
            Paragraph("1.00 (100%)", body_style),
            Paragraph("1.00 (100%)", body_style),
            Paragraph("<b>1.00</b>", body_bold),
            Paragraph("Rank 1: Flawless separation across typos & token splits", body_style)
        ],
        [
            Paragraph("<b>Weighted Fields Model</b>", body_style),
            Paragraph("0.81", body_style),
            Paragraph("1.00 (100%)", body_style),
            Paragraph("0.99 (99%)", body_style),
            Paragraph("<b>1.00</b>", body_bold),
            Paragraph("Rank 2: Domain-specific field weighting balances attributes", body_style)
        ],
        [
            Paragraph("<b>Levenshtein Distance</b>", body_style),
            Paragraph("0.74", body_style),
            Paragraph("0.99 (99%)", body_style),
            Paragraph("0.99 (99%)", body_style),
            Paragraph("0.99", body_style),
            Paragraph("Rank 3: Robust to edits, sensitive to long string shifts", body_style)
        ],
        [
            Paragraph("<b>Jaccard (Word Tokens)</b>", body_style),
            Paragraph("0.41", body_style),
            Paragraph("1.00 (100%)", body_style),
            Paragraph("0.89 (89%)", body_style),
            Paragraph("0.94", body_style),
            Paragraph("Rank 4: Penalized when single typo breaks word identity", body_style)
        ],
        [
            Paragraph("<b>Jaro-Winkler</b>", body_style),
            Paragraph("0.88", body_style),
            Paragraph("0.93 (93%)", body_style),
            Paragraph("0.93 (93%)", body_style),
            Paragraph("0.93", body_style),
            Paragraph("Rank 5: Good prefix metric, but initial abbreviations lower score", body_style)
        ]
    ]
    res_table = Table(res_data, colWidths=[120, 65, 65, 65, 55, 134])
    res_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor("#f0fdf4")),
        ('BACKGROUND', (0, 2), (-1, 2), colors.HexColor("#f0fdf4")),
    ]))
    story.append(res_table)
    story.append(Spacer(1, 12))

    # 7. Applications, Limitations & References
    story.append(Paragraph("7. Applications & Real-World Impact (Slide 12)", h1_style))
    app_text = (
        "&bull; <b>CRM & Customer Master Data Management:</b> Prevents multiple invoicing, duplicate mailings, and fragmented client histories.<br/>"
        "&bull; <b>Healthcare & Patient Registry Linkage:</b> Merges clinical EHR records across hospital branches without medical record duplication.<br/>"
        "&bull; <b>E-Commerce & Retail Catalog Deduplication:</b> Identifies redundant product listings from multiple third-party vendor feeds.<br/>"
        "&bull; <b>Data Warehousing & ETL Pipelines:</b> Serves as an automated data quality gate prior to analytical modeling and training machine learning models."
    )
    story.append(Paragraph(app_text, body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("8. Limitations & Future Scope (Slide 13 & 14)", h1_style))
    lim_text = (
        "<b>Limitations:</b> Evaluated on synthetic data with fixed noise profiles; real datasets exhibit higher variance. "
        "Thresholds require domain-specific tuning. Syntactic string measures do not inherently comprehend nicknames or phonetic nuances.<br/>"
        "<b>Future Scope:</b> Integration of Locality-Sensitive Hashing (MinHash LSH) for million-record scale; supervised machine learning "
        "meta-classifiers (e.g., XGBoost over similarity vectors); and deep learning language representations (Sentence-BERT)."
    )
    story.append(Paragraph(lim_text, body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("9. Academic References (Slide 15)", h1_style))
    refs_text = (
        "[1] A. K. Elmagarmid, P. G. Ipeirotis, and V. S. Verykios, 'Duplicate record detection: A survey,' <i>IEEE Trans. Knowl. Data Eng.</i>, vol. 19, no. 1, pp. 1–16, 2007.<br/>"
        "[2] I. P. Fellegi and A. B. Sunter, 'A theory for record linkage,' <i>J. Amer. Statist. Assoc.</i>, vol. 64, no. 328, pp. 1183–1210, 1969.<br/>"
        "[3] V. I. Levenshtein, 'Binary codes capable of correcting deletions, insertions and reversals,' <i>Soviet Physics Doklady</i>, vol. 10, no. 8, pp. 707–710, 1966.<br/>"
        "[4] W. E. Winkler, 'String comparator metrics and enhanced decision rules in the Fellegi-Sunter model of record linkage,' in <i>Proc. Survey Research Methods</i>, ASA, 1990.<br/>"
        "[5] P. Christen, <i>Data Matching: Concepts and Techniques for Record Linkage, Entity Resolution, and Duplicate Detection</i>. Springer, 2012.<br/>"
        "[6] M. A. Hernández and S. J. Stolfo, 'The merge/purge problem for large databases,' in <i>Proc. ACM SIGMOD</i>, 1995, pp. 127–138.<br/>"
        "[7] A. Z. Broder, 'On the resemblance and containment of documents,' in <i>IEEE SEQUENCES</i>, 1997."
    )
    story.append(Paragraph(refs_text, body_style))

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Publication-quality PDF generated: {output_filename}")
    return output_filename

if __name__ == "__main__":
    generate_pdf_report()
