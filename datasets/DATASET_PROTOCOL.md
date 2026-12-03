# Crossavor Benchmark & Evaluation Protocol

**Document Path:** `datasets/DATASET_PROTOCOL.md`  
**Dataset:** Master $N = 1,113$ canonical L-oligopeptides ($L \in [2, 16]$), Development/Train $N = 947$, Held-Out Test $N = 166$.

---

## 1. Partition Architecture & Structural Constraints

### 1.1 Partition Sizes
- **Master Dataset:** $N = 1,113$ canonical oligopeptides ($L \in [2, 16]$).
- **Development (Training) Partition:** $N = 947$ peptides (85.09%), partitioned into 5 homology-grouped CV folds using `cv_cluster_id` (477 disjoint components).
- **Held-Out Test Partition:** $N = 166$ peptides (14.91%, 131 independent homology clusters).

### 1.2 CV Grouping & Zero-Leakage Structural Invariants
- In `train.csv`, cross-validation grouping MUST use **`cv_cluster_id`** (477 disjoint components), verifying `train_df.groupby('cv_cluster_id')['fold'].nunique().max() == 1`.
- `test.csv` contains **no `fold` column** and shares zero exact sequences, zero $\ge 4$-mers, zero $\ge 5$-mers, zero nested $\ge 3$-residue substrings, and zero pairs with $\ge 70\%$ sequence identity with `train.csv` (maximum cross-split identity: `66.67%`).

---

## 2. Cross-Validation & Model Selection Protocol

- **5-Fold Cross-Validation (`train.csv`, $N = 947$):**
  - **Fold 0 ($N = 209$, 1 cluster):** Isolates the casein-enriched bitter peptide cluster (84.7% bitter, 177 positives) as a class-prior and cluster-composition stress test.
  - **Folds 1-4 ($N = 175, 186, 185, 192$; total $N = 738$, 476 clusters):** Balanced model-selection folds covering all five taste modalities.
  - During each CV fold $f \in \{0, 1, 2, 3, 4\}$, models train strictly on `folds != f` with fold-internal feature standardization and zero test-set access.
- **Model Selection & Ablations:** Hyperparameter optimization, model selection (`crossavor_concat`), and all controlled ablations are performed exclusively on 5-fold CV (`datasets/train.csv`).

---

## 3. Evaluation Endpoints & Decision Threshold Policy

- **Threshold-Free Ranking Metrics:**
  - **Macro-AUPRC (Primary):** Unweighted mean Average Precision (`sklearn.metrics.average_precision_score`) across the 5 basic tastes (bitter, umami, sweet, sour, salty).
  - **Macro-AUROC (Secondary):** Unweighted mean Receiver Operating Characteristic AUC across the 5 basic tastes.
- **Default `0.50` Decision Cutoff Classification Metrics:**
  - **Macro-MCC**, **Macro-F1**, and **Balanced Accuracy** evaluated strictly at the fixed `0.50` probability cutoff without threshold tuning.
- **Stratified Length Reporting:** Performance is additionally audited across Short (2-3 or 2-4 AA), Medium (4-8 or 5-8 AA), and Long (>= 9 AA) oligopeptide regimes.

---

## 4. Statistical Significance Testing

- **Held-Out Test Comparisons:** Bias-Corrected and Accelerated (BCa) paired cluster bootstrap ($B = 10,000$ resamples over all 131 independent `cluster_id` homology clusters in `test.csv`), reporting observed deltas, 95% BCa confidence intervals, and two-sided empirical *p*-values.
- **CV Ablation Comparisons:** Paired cluster bootstrap over all 477 `cv_cluster_id` clusters in `train.csv`.
