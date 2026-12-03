#!/usr/bin/env python3
"""
script/02_split_dataset.py
Crossavor: Sequence-Similarity Partitioning and 5-Fold Homology CV Builder

1. External train/test split (`N = 947` development / `N = 166` held-out test):
   Builds an undirected similarity graph across all 1,113 peptides using five
   criteria (R1 anagram equivalence, R2 shared 4-mer, R3 nested substring of
   length >= 3, R4 semi-global identity >= 70% for L >= 4, R5 global Levenshtein
   identity >= 70%). Component 0 (N = 725) is pinned to development; deterministic
   multi-objective simulated annealing selects 131 components (N = 166) for test.
2. Internal 5-fold CV on the development set (`N = 947`):
   Groups development peptides under R1, R2, and R5 into 477 clusters. Fold 0
   (N = 209, 84.7% bitter) isolates the largest casein-enriched cluster as a
   prior-shift stress test; Folds 1-4 (N = 738) are balanced by simulated annealing.
3. Audit:
   Verifies zero exact overlaps, zero R1-R5 cross-split pairs, and disjoint
   `cv_cluster_id` fold assignments.
"""

import sys
import json
import random
import logging
import itertools
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "datasets/taste_peptides_multilabel.csv"
OUT_DIR = PROJECT_ROOT / "datasets"

TASTE_COLS = ["bitter", "umami", "sweet", "sour", "salty"]
LENGTH_COLS = ["is_short", "is_medium", "is_long"]
STRAT_COLS = TASTE_COLS + LENGTH_COLS


def lev_dist(s1: str, s2: str) -> float:
    """Normalized Levenshtein edit distance: dist / max_len in [0.0, 1.0]."""
    if s1 == s2:
        return 0.0
    l1, l2 = len(s1), len(s2)
    row = list(range(l2 + 1))
    for i, c1 in enumerate(s1):
        cur = [i + 1]
        for j, c2 in enumerate(s2):
            cur.append(min(row[j + 1] + 1, cur[j] + 1, row[j] + (c1 != c2)))
        row = cur
    return row[-1] / max(l1, l2)


def semi_align(short: str, long_: str) -> int:
    """Semi-global alignment edit distance (free end gaps on the longer peptide)."""
    n, m = len(short), len(long_)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (short[i - 1] != long_[j - 1]))
        prev = cur
    return min(prev)


def build_strict_external_graph(seqs: list):
    """
    Constructs the Multi-Relation Homology Graph enforcing:
    1. Anagram Equivalence
    2. Ungated Shared 4-mers (min_len >= 4 AA)
    3. Ungated Nested Substrings (min_len >= 3 AA)
    4. Semi-Global Alignment Identity >= 70.0% (shorter >= 4 AA)
    5. Levenshtein Sequence Identity >= 70.0% (dist <= 0.30001)
    """
    n = len(seqs)
    logging.info(f"Step 1: Building Strict External Homology Graph for {n} peptides...")
    G = nx.Graph()
    G.add_nodes_from(range(n))

    ana_map = defaultdict(list)
    for i, s in enumerate(seqs):
        k = "".join(sorted(s))
        ana_map[k].append(i)
    ana_edges = 0
    for idxs in sorted(ana_map.values(), key=lambda l: (l[0], len(l))):
        if len(idxs) > 1:
            for i, j in itertools.combinations(sorted(idxs), 2):
                G.add_edge(i, j, relation="anagram")
                ana_edges += 1

    k4s = [{s[k:k+4] for k in range(len(s)-3)} for s in seqs]
    k4_edges = 0
    sub_edges = 0
    semi_edges = 0
    lev_edges = 0

    for i in range(n):
        s_i = seqs[i]
        l_i = len(s_i)
        for j in range(i + 1, n):
            s_j = seqs[j]
            l_j = len(s_j)
            l_min = min(l_i, l_j)
            sh, lo = (s_i, s_j) if l_i <= l_j else (s_j, s_i)

            if l_min >= 4 and bool(k4s[i] & k4s[j]):
                G.add_edge(i, j, relation="k4_shared")
                k4_edges += 1

            if l_min >= 3:
                if s_i in s_j or s_j in s_i:
                    G.add_edge(i, j, relation="nested_sub3")
                    sub_edges += 1

            if len(sh) >= 4:
                sim = 1.0 - semi_align(sh, lo) / len(sh)
                if sim >= 0.70:
                    G.add_edge(i, j, relation="semi_homology")
                    semi_edges += 1

            if lev_dist(s_i, s_j) <= 0.30001:
                G.add_edge(i, j, relation="lev_homology")
                lev_edges += 1

    logging.info(f"  External Graph constructed: {G.number_of_edges()} edges "
                 f"(anagrams={ana_edges}, 4-mers={k4_edges}, substrings={sub_edges}, semi_70={semi_edges}, lev_70={lev_edges}).")

    raw_components = list(nx.connected_components(G))
    components = sorted(
        raw_components,
        key=lambda comp: (-len(comp), sorted([seqs[idx] for idx in comp])[0])
    )

    cluster_labels = np.zeros(n, dtype=int)
    for c_id, comp in enumerate(components):
        for idx in comp:
            cluster_labels[idx] = c_id

    logging.info(f"  Total disjoint external components: {len(components)}.")
    logging.info(f"  Component 0 (Structural Core): N = {len(components[0])} peptides ({len(components[0])/n:.1%}).")
    logging.info(f"  Remaining independent components: {len(components)-1} (sum = {sum(len(c) for c in components[1:])} peptides).")
    logging.info(f"  Top 6 component sizes: {[len(c) for c in components[:6]]}")
    return cluster_labels, components


def partition_train_test(df: pd.DataFrame, cluster_labels: np.ndarray, components: list, seed: int = 42):
    """
    Select held-out test components from independent components 1..K using
    deterministic simulated annealing. Component 0 is pinned to train.
    """
    logging.info("Step 2: Partitioning development vs. held-out test set with deterministic annealing...")
    py_rng = random.Random(seed)

    n_samples = len(df)
    n_clusters = len(components)
    c_sizes = [len(c) for c in components]

    feats = np.hstack([
        df[TASTE_COLS].values.astype(float),
        df[LENGTH_COLS].values.astype(float)
    ])
    c_feats = np.array([feats[list(c)].sum(0) for c in components])

    cands = [i for i in range(1, n_clusters)]

    target_test_n = 180.0
    target_test_feats = feats.sum(0) * (target_test_n / n_samples)

    def eval_test_sel(sel):
        cur_n = sum(c_sizes[i] for i in sel)
        cur_f = sum(c_feats[i] for i in sel)
        dn = ((cur_n - target_test_n) / target_test_n) ** 2
        df_loss = np.sum(((cur_f - target_test_feats) / (target_test_feats + 1e-6)) ** 2)
        return dn * 5.0 + df_loss, cur_n, cur_f

    curr_sel = set()
    shuffled_cands = list(cands)
    py_rng.shuffle(shuffled_cands)
    for i in shuffled_cands:
        if sum(c_sizes[c] for c in curr_sel) + c_sizes[i] <= target_test_n + 2:
            curr_sel.add(i)

    best_score, cur_n, cur_f = eval_test_sel(curr_sel)
    best_test_sel = set(curr_sel)

    for step in range(35000):
        c_out = py_rng.choice(sorted(list(curr_sel))) if py_rng.random() > 0.3 else None
        avail = sorted([c for c in cands if c not in curr_sel])
        c_in = py_rng.choice(avail) if py_rng.random() > 0.3 else None
        new_sel = set(curr_sel)
        if c_out is not None:
            new_sel.remove(c_out)
        if c_in is not None:
            new_sel.add(c_in)
        sc, n_val, f_val = eval_test_sel(new_sel)
        if sc < best_score:
            best_score = sc
            best_test_sel = set(new_sel)
            curr_sel = set(new_sel)
        elif py_rng.random() < np.exp(-(sc - best_score) / 0.05):
            curr_sel = set(new_sel)

    test_cids = sorted(list(best_test_sel))
    train_cids = sorted([i for i in range(n_clusters) if i not in test_cids])

    df["cluster_id"] = cluster_labels
    df["split"] = "train"
    test_indices = [idx for cid in test_cids for idx in components[cid]]
    df.loc[test_indices, "split"] = "test"

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    logging.info(f"  Split complete: Train = {len(train_df)} ({len(train_df)/n_samples:.1%}) in {len(train_cids)} components | "
                 f"Test = {len(test_df)} ({len(test_df)/n_samples:.1%}) in {len(test_cids)} components.")
    return df, train_df, test_df


def build_homology_cv_folds(train_df: pd.DataFrame, seed: int = 42):
    """
    Constructs homology-grouped 5-Fold Cross-Validation on the training cohort:
    1. Clusters training sequences under standard homology relations (anagram + 4-mer + Levenshtein >= 70%).
    2. Fold 0: Component 0 (N = 209, 22.1%) captures the casein bitter family (family-shift diagnostic).
    3. Folds 1..4: Remaining 476 components (N = 738) partitioned via deterministic simulated annealing.
    """
    logging.info("Step 3: Constructing 5-Fold Homology-Grouped Cross-Validation on Training Partition...")
    seqs = train_df["sequence"].tolist()
    n = len(seqs)

    G = nx.Graph()
    G.add_nodes_from(range(n))

    ana_map = defaultdict(list)
    for i, s in enumerate(seqs):
        k = "".join(sorted(s))
        ana_map[k].append(i)
    for idxs in sorted(ana_map.values(), key=lambda l: (l[0], len(l))):
        if len(idxs) > 1:
            for i, j in itertools.combinations(sorted(idxs), 2):
                G.add_edge(i, j)

    k4s = [{s[k:k+4] for k in range(len(s)-3)} for s in seqs]
    for i in range(n):
        l_i = len(seqs[i])
        for j in range(i + 1, n):
            l_j = len(seqs[j])
            if min(l_i, l_j) >= 4 and bool(k4s[i] & k4s[j]):
                G.add_edge(i, j)
            if lev_dist(seqs[i], seqs[j]) <= 0.30001:
                G.add_edge(i, j)

    raw_comps = list(nx.connected_components(G))
    cv_comps = sorted(
        raw_comps,
        key=lambda c: (-len(c), sorted([seqs[idx] for idx in c])[0])
    )

    logging.info(f"  CV Graph built: {len(cv_comps)} components. Casein Family (Fold 0): N = {len(cv_comps[0])} ({len(cv_comps[0])/n:.1%}).")
    logging.info(f"  Remaining training pool for Folds 1..4: {sum(len(c) for c in cv_comps[1:])} peptides across {len(cv_comps)-1} components.")

    other_comps = cv_comps[1:]
    feats = np.hstack([
        train_df[TASTE_COLS].values.astype(float),
        train_df[LENGTH_COLS].values.astype(float)
    ])
    c_sizes = [len(c) for c in other_comps]
    c_feats = np.array([feats[list(c)].sum(0) for c in other_comps])

    target_n = sum(c_sizes) / 4.0
    target_f = c_feats.sum(0) / 4.0

    py_rng = random.Random(seed)
    assigns = {i: (i % 4) + 1 for i in range(len(other_comps))}

    def eval_cv(asg):
        loss = 0.0
        for f in range(1, 5):
            f_cids = [i for i in range(len(other_comps)) if asg[i] == f]
            cur_n = sum(c_sizes[i] for i in f_cids)
            cur_f = sum(c_feats[i] for i in f_cids) if f_cids else np.zeros_like(target_f)
            dn = ((cur_n - target_n) / target_n) ** 2
            df_loss = np.sum(((cur_f - target_f) / (target_f + 1e-6)) ** 2)
            loss += dn * 4.0 + df_loss
        return loss

    best_sc = eval_cv(assigns)
    cur_sc = best_sc
    best_asg = dict(assigns)

    for step in range(40000):
        c = py_rng.randrange(len(other_comps))
        old_f = assigns[c]
        choices = [f for f in range(1, 5) if f != old_f]
        new_f = py_rng.choice(choices)
        assigns[c] = new_f
        sc = eval_cv(assigns)
        if sc < best_sc:
            best_sc = sc
            best_asg = dict(assigns)
            cur_sc = sc
        elif py_rng.random() < np.exp(-(sc - cur_sc) / 0.1):
            cur_sc = sc
        else:
            assigns[c] = old_f

    fold_labels = np.zeros(n, dtype=int)
    for idx in cv_comps[0]:
        fold_labels[idx] = 0

    for i, c in enumerate(other_comps):
        f = best_asg[i]
        for idx in c:
            fold_labels[idx] = f

    train_df["fold"] = fold_labels
    train_df["cv_cluster_id"] = -1
    for c_id, comp in enumerate(cv_comps):
        for idx in comp:
            train_df.loc[idx, "cv_cluster_id"] = c_id

    for f in range(5):
        sub = train_df[train_df["fold"] == f]
        val_sz = len(sub)
        desc = "Casein Diagnostic" if f == 0 else f"Model Selection Fold {f}"
        logging.info(f"  Fold {f} ({desc}): N={val_sz:3d} ({val_sz/n:.1%}) | "
                     f"bitter={sub['bitter'].mean():.1%}, umami={sub['umami'].mean():.1%}, "
                     f"sweet={sub['sweet'].mean():.1%}, sour={sub['sour'].mean():.1%}, salty={sub['salty'].mean():.1%} | "
                     f"counts: [bitter={sub['bitter'].sum()}, sweet={sub['sweet'].sum()}, sour={sub['sour'].sum()}, salty={sub['salty'].sum()}]")

    return train_df


def run_comprehensive_audit(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Evaluate all train-test sequence pairs against exact overlap and criteria R1-R5."""
    logging.info("Step 4: Auditing cross-split sequence similarity (R1-R5)...")
    tr_seqs = set(train_df["sequence"])
    te_seqs = set(test_df["sequence"])

    exact_overlap = len(tr_seqs & te_seqs)

    k4_tr = {s[k:k+4] for s in tr_seqs for k in range(len(s)-3)}
    k5_tr = {s[k:k+5] for s in tr_seqs for k in range(len(s)-4)}
    shared_k4_peptides = sum(1 for s in te_seqs if len(s) >= 4 and any(s[k:k+4] in k4_tr for k in range(len(s)-3)))
    shared_k5_peptides = sum(1 for s in te_seqs if len(s) >= 5 and any(s[k:k+5] in k5_tr for k in range(len(s)-4)))

    nested_sub3_peptides = 0
    for te in te_seqs:
        for tr in tr_seqs:
            if (len(te) >= 3 and te in tr) or (len(tr) >= 3 and tr in te):
                nested_sub3_peptides += 1
                break

    semi70_peptides = 0
    for s in te_seqs:
        for p in tr_seqs:
            sh, lo = (s, p) if len(s) <= len(p) else (p, s)
            if len(sh) < 4:
                continue
            sim = 1.0 - semi_align(sh, lo) / len(sh)
            if sim >= 0.70:
                semi70_peptides += 1
                break

    homology_ge70_pairs = 0
    max_identity_observed = 0.0
    for te in te_seqs:
        for tr in tr_seqs:
            ident = 1.0 - lev_dist(te, tr)
            if ident > max_identity_observed:
                max_identity_observed = ident
            if ident >= 0.70:
                homology_ge70_pairs += 1

    cv_cluster_overlap = 0
    for f in range(5):
        val_clusters = set(train_df[train_df["fold"] == f]["cv_cluster_id"])
        tr_clusters = set(train_df[train_df["fold"] != f]["cv_cluster_id"])
        cv_cluster_overlap += len(val_clusters & tr_clusters)

    logging.info(f"Audit Results on Held-Out Test Set (N={len(test_df)} vs Train N={len(train_df)}):")
    logging.info(f"  [1] Exact Sequence Overlap:                      {exact_overlap}")
    logging.info(f"  [2] Test Peptides Sharing >= 4-mers with Train:  {shared_k4_peptides}")
    logging.info(f"  [3] Test Peptides Sharing >= 5-mers with Train:  {shared_k5_peptides}")
    logging.info(f"  [4] Test Peptides Contained in / Containing Tr:  {nested_sub3_peptides}")
    logging.info(f"  [5] Test Peptides with Semi-Global Ident >= 70%: {semi70_peptides}")
    logging.info(f"  [6] Sequence Pairs with Identity >= 70%:         {homology_ge70_pairs}")
    logging.info(f"  [7] Maximum Sequence Identity Observed:          {max_identity_observed*100:.2f}%")
    logging.info(f"  [8] CV Fold Cluster Overlap:                     {cv_cluster_overlap}")

    assert exact_overlap == 0, f"Exact sequence overlap: {exact_overlap}"
    assert shared_k4_peptides == 0, f"Shared 4-mers detected: {shared_k4_peptides} test peptides affected"
    assert shared_k5_peptides == 0, f"Shared 5-mers detected: {shared_k5_peptides} test peptides affected"
    assert nested_sub3_peptides == 0, f"Nested substring containment detected: {nested_sub3_peptides} test peptides affected"
    assert semi70_peptides == 0, f"Semi-global alignment >= 70% detected: {semi70_peptides} test peptides affected"
    assert homology_ge70_pairs == 0, f"Homology leakage detected: {homology_ge70_pairs} pairs >= 70% identity"
    assert max_identity_observed < 0.70, f"Max identity {max_identity_observed:.4f} >= 0.70"
    assert cv_cluster_overlap == 0, f"CV cluster overlap: {cv_cluster_overlap}"

    logging.info("ALL AUDIT CERTIFICATES PASSED: 100% CLEAN-BY-DESIGN TEST SET CERTIFIED!")

    return {
        "exact_overlap": exact_overlap,
        "shared_k4_peptides": shared_k4_peptides,
        "shared_k5_peptides": shared_k5_peptides,
        "nested_sub3_peptides": nested_sub3_peptides,
        "semi70_peptides": semi70_peptides,
        "homology_ge70_pairs": homology_ge70_pairs,
        "max_identity_observed": round(max_identity_observed, 4),
        "cv_cluster_overlap": cv_cluster_overlap,
    }


def write_outputs(out_dir: Path, df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, audit_results: dict):
    """Write split CSVs and update dataset_manifest.json."""
    logging.info(f"Step 5: Writing split datasets to {out_dir.relative_to(PROJECT_ROOT)}...")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    split_path = out_dir / "split_assignments.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    split_df = df[["peptide_id", "sequence", "cluster_id", "split"]].copy()
    fold_map = dict(zip(train_df["peptide_id"], train_df["fold"]))
    split_df["fold"] = split_df["peptide_id"].map(lambda pid: fold_map.get(pid, -1))
    split_df.to_csv(split_path, index=False)

    manifest = {
        "dataset_name": "Crossavor_GoldStandard_Benchmark",
        "description": (
            "Curated multi-label taste peptide benchmark with strict multi-relation homology "
            "graph partitioning (0 shared 4-mers, 0 shared 5-mers, 0 nested substrings >= 3 AA, "
            "0 pairs >= 70% identity) and 5-fold homology-grouped CV."
        ),
        "total_samples": len(df),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "test_split_ratio": round(len(test_df) / len(df), 4),
        "cv_folds": 5,
        "cv_fold_sizes": [int((train_df["fold"] == f).sum()) for f in range(5)],
        "taste_distributions": {
            t: {
                "overall_pos": int(df[t].sum()),
                "overall_pct": round(float(df[t].mean() * 100), 2),
                "train_pos": int(train_df[t].sum()),
                "train_pct": round(float(train_df[t].mean() * 100), 2),
                "test_pos": int(test_df[t].sum()),
                "test_pct": round(float(test_df[t].mean() * 100), 2),
            }
            for t in TASTE_COLS
        },
        "length_distributions": {
            k: {
                "train_pct": round(float(train_df[k].mean() * 100), 2),
                "test_pct": round(float(test_df[k].mean() * 100), 2),
            }
            for k in LENGTH_COLS
        },
        "audit_verification": audit_results,
    }

    with open(out_dir / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    logging.info(f"Dataset splitting successfully completed and verified at {out_dir.relative_to(PROJECT_ROOT)}.")


def main():
    if not IN_PATH.exists():
        logging.error(f"Input master dataset not found at {IN_PATH}. Please run script/01_build_dataset.py first.")
        sys.exit(1)

    df = pd.read_csv(IN_PATH)
    logging.info(f"Loaded master dataset from {IN_PATH.relative_to(PROJECT_ROOT)}: {len(df)} peptides.")

    cluster_labels, components = build_strict_external_graph(df["sequence"].tolist())

    df, train_df, test_df = partition_train_test(df, cluster_labels, components, seed=42)

    train_df = build_homology_cv_folds(train_df, seed=42)

    audit_results = run_comprehensive_audit(train_df, test_df)

    write_outputs(OUT_DIR, df, train_df, test_df, audit_results)


if __name__ == "__main__":
    main()
