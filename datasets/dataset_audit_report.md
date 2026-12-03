# Crossavor Benchmark Specification and Partition Audit

**Document Path:** `datasets/dataset_audit_report.md`  
**Dataset Name:** `Crossavor_Benchmark`  
**Status:** **Zero Cross-Split R1-R5 Violations for Sequences >= 3 AA; Dipeptide Containment and Study Overlap Documented**  

---

## 1. Dataset Overview & Provenance

The Crossavor dataset integrates canonical L-amino-acid taste oligopeptides ($L \in [2, 16]$) from two public repositories:
1. **TastePepAI Database:** 1,111 unique verified oligopeptides.
2. **TastePeptidesDB (TPDB / Auto_Taste_ML):** 437 unique canonical sequences (435 overlapping TastePepAI + 2 additional umami oligopeptides).
3. **Primary Literature Provenance:** Enriched with peer-reviewed literature DOIs (*JAFC*, *Food Chemistry*, *Nature Scientific Reports*, etc.).

Total Curated Master Set: **1,113 peptides** across 5 basic taste modalities.

---

## 2. Partition Summary & Class Balance

Partitioning was performed using a **Strict External Multi-Relation Homology Graph** (ungated 4-mers, ungated 3-mer substrings, anagrams, semi-global alignment $\ge 70\%$, and Levenshtein distance cut at $D \le 0.30$ / $\ge 70\%$ sequence identity):

| Split Cohort | Total Peptides | Bitter Positives (%) | Umami Positives (%) | Sweet Positives (%) | Sour Positives (%) | Salty Positives (%) | Short (2-4 AA) | Med (5-8 AA) | Long (9-16 AA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Master Dataset** | **1113** | 531 (47.7%) | 573 (51.5%) | 156 (14.0%) | 199 (17.9%) | 140 (12.6%) | 41.6% | 35.6% | 22.8% |
| **Training Set** | **947** | 455 (48.0%) | 479 (50.6%) | 132 (13.9%) | 169 (17.8%) | 118 (12.5%) | 40.3% | 36.2% | 23.4% |
| **Held-Out Test Set** | **166** | 76 (45.8%) | 94 (56.6%) | 24 (14.5%) | 30 (18.1%) | 22 (13.3%) | 48.8% | 31.9% | 19.3% |

### 5-Fold Cross-Validation Distribution (Training Partition, N = 947):
- **Fold 0 (Casein-Enriched Stress Test):** $N=209$ (22.1%) | Bitter: 177 (84.7%), Umami: 32 (15.3%), Sweet: 9 (4.3%), Sour: 5 (2.4%), Salty: 4 (1.9%)
- **Fold 1 (Model Selection Fold 1):** $N=175$ (18.5%) | Bitter: 64 (36.6%), Umami: 111 (63.4%), Sweet: 30 (17.1%), Sour: 42 (24.0%), Salty: 28 (16.0%)
- **Fold 2 (Model Selection Fold 2):** $N=186$ (19.6%) | Bitter: 66 (35.5%), Umami: 107 (57.5%), Sweet: 34 (18.3%), Sour: 42 (22.6%), Salty: 32 (17.2%)
- **Fold 3 (Model Selection Fold 3):** $N=185$ (19.5%) | Bitter: 75 (40.5%), Umami: 114 (61.6%), Sweet: 31 (16.8%), Sour: 40 (21.6%), Salty: 26 (14.1%)
- **Fold 4 (Model Selection Fold 4):** $N=192$ (20.3%) | Bitter: 73 (38.0%), Umami: 115 (59.9%), Sweet: 28 (14.6%), Sour: 40 (20.8%), Salty: 28 (14.6%)

---

## 3. Cross-Split Sequence-Similarity Audit

All pairwise comparisons between `train.csv` and `test.csv` were audited:

| Audit Check | Permitted Max | Observed Count | Compliance Status |
| :--- | :---: | :---: | :---: |
| **Exact Sequence Overlap** | 0 | **0** | PASSED (Zero Overlap) |
| **Test Peptides Sharing $\ge 4$-mers with Train** | 0 | **0** | PASSED (Zero Motif Leakage) |
| **Test Peptides Sharing $\ge 5$-mers with Train** | 0 | **0** | PASSED (Zero Motif Leakage) |
| **Test Peptides Contained in / Containing Train ($\ge 3$ AA)** | 0 | **0** | PASSED (Zero Substring Leakage) |
| **Test Peptides with Semi-Global Ident $\ge 70\%$** | 0 | **0** | PASSED (Zero Alignment Leakage) |
| **Sequence Pairs with Identity $\ge 70\%$** | 0 | **0** | PASSED (Zero Homology Leakage) |
| **Maximum Sequence Identity Across Splits** | < 70% | **66.67%** | PASSED (< 70% Threshold) |
| **Cross-Validation Fold Cluster Leakage** | 0 | **0** | PASSED (Strict Disjointness) |

---

## 4. Methodological Scope, Documented Caveats & Publication Limitations

In accordance with rigorous peer review standards, the following methodological boundaries are explicitly stated and pre-registered:

1. **CV Folds Decoupled from 3-Residue Containment:**  
   Internal CV folds in `train.csv` are clustered on anagrams, 4-mers, and Levenshtein identity $\ge 70\%$, omitting ungated 3-mer containment to prevent the 725-peptide Component 0 from collapsing CV folds. Consequently, 58-78 peptides per fold (33-37%) are nested substrings of peptides in another fold, and 134 of 209 Fold 0 peptides share R3 or R4 neighbors with Folds 1-4. Fold 0 therefore serves as a class-prior and cluster-composition stress test rather than a strictly family-disjoint split, whereas `test.csv` enforces zero leakage across all five criteria R1-R5 for $L \ge 3$ AA.
2. **Test Set Length Composition:**  
   Test set peptides are skewed toward short lengths (47.6% $\le 3$ AA vs 32.8% in Master; median length 5 vs 6 AA; 64 dipeptides). Model evaluations on `test.csv` are additionally stratified by length bins: Short ($\le 3$ AA), Medium (4-8 AA), and Long ($\ge 9$ AA).
3. **Statistical Power on Rare Tastes:**  
   With $N = 166$ test peptides, positive counts for rare tastes are limited (Salty $N = 22$, Sweet $N = 24$, Sour $N = 30$). At an AUC of 0.75, the 95% confidence interval half-width is $\approx \pm 0.11$ to $0.12$. Differences below 0.10 AUC on individual rare tastes cannot be claimed as statistically distinct on the test set alone; model comparisons must use paired cluster bootstrap across folds.
4. **Study-Level Literature Overlap:**  
   20 of the 26 unique DOIs in `test.csv` (affecting 45 of 51 DOI-bearing test peptides) also appear on training instances. Literature provenance is shared across food protein hydrolysates.
5. **Dipeptide Containment:**  
   61 of the 64 test dipeptides are contained inside longer training peptides. Enforcing zero containment on 2-mers is combinatorially unavoidable in a 20-letter alphabet over 1,113 sequences. The zero-leakage guarantee applies strictly to peptides of $\ge 3$ residues under relations R1-R5.
6. **Positive-Unlabeled Nature:**  
   All taste labels originate from sensory evaluation literature where unobserved tastes are recorded as 0 (unlabeled) rather than verified negative. Prospective sequence candidates therefore require independent experimental validation.
7. **CV Grouping Identity:**  
   Downstream models must strictly use `cv_cluster_id` (477 components) for cross-validation grouping. `cluster_id` reflects master external graph components and must NEVER be used for CV grouping.
