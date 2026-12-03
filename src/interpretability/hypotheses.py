"""
src/interpretability/hypotheses.py
Prospective Mechanistic Hypothesis Generation & Wet-Lab Design Suite
Provides:
  1. `run_exopeptidase_truncations`:
       Sequential N- and C-terminal cleavage trajectories down to dipeptides on
       confident positive peptides (`L >= 5`), extracting minimal taste-retaining
       cores (`prob >= 0.50`) and terminal cleavage asymmetry.
  2. `run_pairwise_epistasis_scan`:
       Pairwise Ala/Gly double-mutant vs. additive single-mutant logit
       non-additivity calibrated against the isolated label-permutation retrain
       null with Benjamini-Hochberg FDR.
  3. `build_wetlab_hypothesis_panels`:
       Consolidated prospective wet-lab validation cohorts (isosteric charge
       ablation, sequence-order reversals, exopeptidase minimal cores, epistatic
       double mutants) with auxiliary SPPS feasibility/solubility screen, safety
       disclaimer, and ready-to-export SPPS planning CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.interpretability.core import (
    LiveMultimodalEncoder,
    benjamini_hochberg,
    score_crossavor_bundle,
)
from src.models.crossavor import TASTES


def run_exopeptidase_truncations(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    max_per_taste: int = 12,
    prob_threshold: float = 0.50,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """
    Simulate stepwise N-terminal (`seq[k:]`) and C-terminal (`seq[:-k]`)
    exopeptidase cleavage down to length 2 on confident true positives (`L >= 5`).
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    folds = split_data["folds"]

    wt_pred = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )
    wt_probs, wt_logits = wt_pred["probs"], wt_pred["logits"]

    selected: List[Tuple[int, int]] = []
    for j in range(len(TASTES)):
        cands = [i for i in range(len(seqs)) if y[i, j] == 1 and len(seqs[i]) >= 5 and wt_probs[i, j] >= prob_threshold]
        cands.sort(key=lambda idx: (-float(wt_probs[idx, j]), pids[idx]))
        for idx in cands[:max_per_taste]:
            selected.append((idx, j))

    trunc_items: List[Tuple[int, int, str, int, str]] = []
    for orig_i, t_idx in selected:
        s = seqs[orig_i]
        L = len(s)
        for cut_k in range(1, L - 1):
            trunc_items.append((orig_i, t_idx, "N_cut", cut_k, s[cut_k:]))
            trunc_items.append((orig_i, t_idx, "C_cut", cut_k, s[:-cut_k]))

    if not trunc_items:
        return {"split": split, "n_trajectories": 0, "summary_by_taste": {}, "trajectories": []}

    t_seqs = [item[4] for item in trunc_items]
    t_folds = np.array([int(folds[item[0]]) for item in trunc_items], dtype=int) if folds is not None else None
    enc = encoder.encode_sequences(t_seqs, batch_size=batch_size)
    pred_t = score_crossavor_bundle(
        loaded_ckpts, enc,
        folds=t_folds, fold_matched=fold_matched,
    )
    t_logits, t_probs = pred_t["logits"], pred_t["probs"]

    grouped: Dict[Tuple[int, int], Dict[str, List[Dict[str, Any]]]] = {}
    for k_i, (orig_i, t_idx, end, cut_k, sub_seq) in enumerate(trunc_items):
        grouped.setdefault((orig_i, t_idx), {"N_cut": [], "C_cut": []})[end].append({
            "cut_k": cut_k,
            "length": len(sub_seq),
            "sequence": sub_seq,
            "logit": round(float(t_logits[k_i, t_idx]), 4),
            "prob": round(float(t_probs[k_i, t_idx]), 4),
            "delta_logit": round(float(t_logits[k_i, t_idx] - wt_logits[orig_i, t_idx]), 4),
        })

    trajectories: List[Dict[str, Any]] = []
    summary_by_taste: Dict[str, Any] = {}
    for j, t in enumerate(TASTES):
        n_first, c_first, core_lens = [], [], []
        for (orig_i, t_idx), dirs in grouped.items():
            if t_idx != j:
                continue
            n_list = sorted(dirs["N_cut"], key=lambda r: r["cut_k"])
            c_list = sorted(dirs["C_cut"], key=lambda r: r["cut_k"])
            n_first.append(n_list[0]["delta_logit"])
            c_first.append(c_list[0]["delta_logit"])
            active = [r for r in (n_list + c_list) if r["prob"] >= prob_threshold]
            min_core = min(active, key=lambda r: (r["length"], -r["prob"])) if active else None
            if min_core is not None:
                core_lens.append(min_core["length"])
            trajectories.append({
                "peptide_id": pids[orig_i],
                "sequence": seqs[orig_i],
                "length": len(seqs[orig_i]),
                "taste": t,
                "wt_prob": round(float(wt_probs[orig_i, j]), 4),
                "wt_logit": round(float(wt_logits[orig_i, j]), 4),
                "minimal_active_core": min_core,
                "N_cut": n_list,
                "C_cut": c_list,
            })
        summary_by_taste[t] = {
            "n_trajectories": len(n_first),
            "mean_first_N_cut_delta_logit": round(float(np.mean(n_first)), 4) if n_first else None,
            "mean_first_C_cut_delta_logit": round(float(np.mean(c_first)), 4) if c_first else None,
            "c_minus_n_asymmetry": round(float(np.mean(c_first) - np.mean(n_first)), 4) if n_first else None,
            "median_minimal_core_len": round(float(np.median(core_lens)), 2) if core_lens else None,
        }

    return {
        "split": split,
        "n_trajectories": len(trajectories),
        "summary_by_taste": summary_by_taste,
        "trajectories": trajectories,
    }


def run_pairwise_epistasis_scan(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    results_dir: Path,
    device: torch.device,
    max_peptides_per_taste: int = 8,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """
    Quantify pairwise logit non-additivity (epistasis) on confident positive
    peptides (`4 <= L <= 10`):
      epsilon(i, j) = Δlogit(mut_i, mut_j) - [Δlogit(mut_i) + Δlogit(mut_j)]
    using Ala (or Gly if wild-type is Ala) substitutions, calibrated against
    the isolated label-permutation retrain null with BH-FDR adjustment.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    folds = split_data["folds"]

    wt_pred = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )
    wt_probs, wt_logits = wt_pred["probs"], wt_pred["logits"]

    null_dir = results_dir / "interpretability" / "label_perm_null"
    null_ckpts: List[Dict[str, Any]] = []
    if null_dir.exists() and list(null_dir.glob("*.pt")):
        from src.models.crossavor import CrossavorModel
        from src.models.crossavor_splitplr import CrossavorSplitPLRModel

        null_loaded = []
        for c_i, path in enumerate(sorted(null_dir.glob("*.pt"))):
            ck = torch.load(path, map_location=device, weights_only=False)
            dims = ck.get("dims", {"pep_dim": 480, "mol_dim": 384, "bio_dim": 130, "len_dim": 4})
            if "sc_cont_mean" in ck and "cont_idx" in ck:
                hp = dict(ck.get("hp", ck.get("config", {})))
                cont_idx = [int(i) for i in ck["cont_idx"]]
                bin_idx = [int(i) for i in ck["bin_idx"]]
                bio_dim = len(cont_idx) + len(bin_idx)
                m: Any = CrossavorSplitPLRModel(
                    hp=hp, cont_idx=cont_idx, bin_idx=bin_idx,
                    pep_dim=int(dims.get("pep_dim", 480)),
                    mol_dim=int(dims.get("mol_dim", 384)),
                    len_dim=int(dims.get("len_dim", 4)),
                ).to(device)
                m.load_state_dict(ck["model_state_dict"], strict=True)
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                mc = np.asarray(ck["sc_cont_mean"], dtype=np.float32)
                sc_c = np.asarray(ck["sc_cont_scale"], dtype=np.float32)
                sc_c = np.where(sc_c == 0.0, 1.0, sc_c)
                mean_full = np.zeros(bio_dim, dtype=np.float32)
                scale_full = np.ones(bio_dim, dtype=np.float32)
                cont_mask = np.zeros(bio_dim, dtype=bool)
                mean_full[cont_idx] = mc
                scale_full[cont_idx] = sc_c
                cont_mask[cont_idx] = True
                null_loaded.append({
                    "path": path, "is_split_plr": True,
                    "fold": int(ck.get("fold", 0)), "seed_idx": int(ck.get("seed_idx", c_i)),
                    "config": hp, "dims": dict(dims), "cont_idx": cont_idx, "bin_idx": bin_idx,
                    "model": m, "bio_dim": bio_dim,
                    "sc16_mean": mean_full, "sc16_scale": scale_full,
                    "sc16_mean_t": torch.tensor(mean_full, dtype=torch.float32, device=device),
                    "sc16_scale_t": torch.tensor(scale_full, dtype=torch.float32, device=device),
                    "cont_mask_t": torch.tensor(cont_mask, dtype=torch.bool, device=device),
                })
            else:
                m = CrossavorModel(
                    config=ck["config"],
                    pep_dim=int(dims["pep_dim"]),
                    mol_dim=int(dims["mol_dim"]),
                    bio_dim=int(dims["bio_dim"]),
                    len_dim=int(dims.get("len_dim", 4)),
                ).to(device)
                m.load_state_dict(ck["model_state_dict"])
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                mean = np.asarray(ck["sc16_mean"], dtype=np.float32)
                scale = np.where(np.asarray(ck["sc16_scale"], dtype=np.float32) == 0.0, 1.0, np.asarray(ck["sc16_scale"], dtype=np.float32))
                null_loaded.append({
                    "path": path, "is_split_plr": False,
                    "fold": int(ck.get("fold", 0)), "seed_idx": int(ck.get("seed_idx", c_i)),
                    "config": dict(ck["config"]), "dims": dict(dims), "model": m, "bio_dim": len(mean),
                    "sc16_mean": mean, "sc16_scale": scale,
                    "sc16_mean_t": torch.tensor(mean, dtype=torch.float32, device=device),
                    "sc16_scale_t": torch.tensor(scale, dtype=torch.float32, device=device),
                    "cont_mask_t": None,
                })
        null_ckpts = null_loaded

    chosen: List[Tuple[int, int]] = []
    for j in range(len(TASTES)):
        cands = [i for i in range(len(seqs)) if y[i, j] == 1 and 4 <= len(seqs[i]) <= 10 and wt_probs[i, j] >= 0.50]
        cands.sort(key=lambda idx: (-float(wt_probs[idx, j]), pids[idx]))
        for idx in cands[:max_peptides_per_taste]:
            chosen.append((idx, j))

    mut_idx_map: Dict[Tuple[str, int], int] = {}
    mut_seqs: List[str] = []
    mut_folds: List[int] = []

    def _register(mseq: str, f_val: int) -> int:
        key = (mseq, f_val)
        if key not in mut_idx_map:
            mut_idx_map[key] = len(mut_seqs)
            mut_seqs.append(mseq)
            mut_folds.append(f_val)
        return mut_idx_map[key]

    pair_specs: List[Tuple[int, int, int, int, int, int, int]] = []
    for orig_i, t_idx in chosen:
        s = seqs[orig_i]
        L = len(s)
        f_val = int(folds[orig_i]) if folds is not None else 0
        for p_a in range(L):
            aa_a = "G" if s[p_a] == "A" else "A"
            id_a = _register(s[:p_a] + aa_a + s[p_a + 1 :], f_val)
            for p_b in range(p_a + 1, L):
                aa_b = "G" if s[p_b] == "A" else "A"
                id_b = _register(s[:p_b] + aa_b + s[p_b + 1 :], f_val)
                id_ab = _register(s[:p_a] + aa_a + s[p_a + 1 : p_b] + aa_b + s[p_b + 1 :], f_val)
                pair_specs.append((orig_i, t_idx, p_a, p_b, id_a, id_b, id_ab))

    if not pair_specs:
        return {"split": split, "n_pairs_tested": 0, "top_pairs": []}

    enc = encoder.encode_sequences(mut_seqs, batch_size=batch_size)
    m_folds_arr = np.array(mut_folds, dtype=int) if folds is not None else None
    m_logits = score_crossavor_bundle(
        loaded_ckpts, enc,
        folds=m_folds_arr, fold_matched=fold_matched,
    )["logits"]

    null_abs_pool: List[float] = []
    if null_ckpts:
        wt_null = score_crossavor_bundle(
            null_ckpts, split_data,
            fold_matched=False,
            overrides={"mol_tyche": None},
        )["logits"]
        m_null = score_crossavor_bundle(
            null_ckpts, enc,
            fold_matched=False,
        )["logits"]
        for orig_i, t_idx, _pa, _pb, id_a, id_b, id_ab in pair_specs:
            da = float(m_null[id_a, t_idx] - wt_null[orig_i, t_idx])
            db = float(m_null[id_b, t_idx] - wt_null[orig_i, t_idx])
            dab = float(m_null[id_ab, t_idx] - wt_null[orig_i, t_idx])
            null_abs_pool.append(abs(dab - (da + db)))
    null_arr = np.asarray(null_abs_pool, dtype=np.float64) if null_abs_pool else None

    rows: List[Dict[str, Any]] = []
    raw_p: List[float] = []
    for orig_i, t_idx, p_a, p_b, id_a, id_b, id_ab in pair_specs:
        s = seqs[orig_i]
        da = float(m_logits[id_a, t_idx] - wt_logits[orig_i, t_idx])
        db = float(m_logits[id_b, t_idx] - wt_logits[orig_i, t_idx])
        dab = float(m_logits[id_ab, t_idx] - wt_logits[orig_i, t_idx])
        eps = dab - (da + db)
        p_emp = (
            float((np.sum(null_arr >= abs(eps)) + 1.0) / (len(null_arr) + 1.0))
            if (null_arr is not None and len(null_arr) > 0)
            else 1.0
        )
        raw_p.append(p_emp)
        rows.append({
            "peptide_id": pids[orig_i],
            "sequence": s,
            "taste": TASTES[t_idx],
            "pos_a": p_a + 1, "aa_a": s[p_a],
            "pos_b": p_b + 1, "aa_b": s[p_b],
            "seq_separation": p_b - p_a,
            "delta_single_a": round(da, 4),
            "delta_single_b": round(db, 4),
            "delta_double": round(dab, 4),
            "epistasis_epsilon": round(eps, 4),
            "abs_epsilon": round(abs(eps), 4),
            "p_empirical_vs_null": round(p_emp, 5),
        })

    for r, qv in zip(rows, benjamini_hochberg(raw_p)):
        r["q_bh"] = qv

    # Capture full distributions before sorting descending to avoid truncation bias.
    obs_abs_all = [r["abs_epsilon"] for r in rows]
    rows.sort(key=lambda r: -r["abs_epsilon"])

    return {
        "split": split,
        "n_pairs_tested": len(rows),
        "obs_median_abs_epsilon": round(float(np.median(obs_abs_all)), 4),
        "obs_p95_abs_epsilon": round(float(np.percentile(obs_abs_all, 95)), 4),
        "null_median_abs_epsilon": round(float(np.median(null_arr)), 4) if null_arr is not None else None,
        "null_p95_abs_epsilon": round(float(np.percentile(null_arr, 95)), 4) if null_arr is not None else None,
        "n_fdr_significant_q05": int(sum(1 for r in rows if r["q_bh"] < 0.05)),
        "obs_abs_eps_sample": [round(float(x), 4) for x in obs_abs_all],
        "null_abs_eps_sample": [round(float(x), 4) for x in null_arr] if null_arr is not None else [],
        "top_pairs": rows[:40],
    }


def _spps_screen(seq: str) -> Dict[str, Any]:
    L = len(seq)
    hyd_frac = sum(aa in "FWYLIVMC" for aa in seq) / max(L, 1)
    n_ion = sum(aa in "DEKRH" for aa in seq)
    flags = []
    if hyd_frac > 0.75 and n_ion == 0:
        flags.append("low_aqueous_solubility_risk")
    if "C" in seq:
        flags.append("cysteine_oxidation_precaution")
    if "M" in seq:
        flags.append("methionine_oxidation_precaution")
    if L > 12:
        flags.append("longer_spps_coupling")
    return {
        "length": L,
        "hydrophobic_fraction": round(hyd_frac, 3),
        "n_ionizable_residues": int(n_ion),
        "spps_feasibility": "high" if not flags else "moderate_with_precautions",
        "flags": ";".join(flags) if flags else "none",
    }


def _load_known_corpus_map(project_root: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Load all curated benchmark sequences (train + test) for strict novelty & retrospective validation."""
    if project_root is None:
        return {}
    known: Dict[str, Dict[str, Any]] = {}
    for split_name, fname in (("train", "train.csv"), ("test", "test.csv")):
        csv_p = Path(project_root) / "datasets" / fname
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        for row in df.itertuples(index=False):
            sq = str(getattr(row, "sequence")).strip().upper()
            known[sq] = {
                "split": split_name,
                "peptide_id": str(getattr(row, "peptide_id")),
                "y": [int(getattr(row, t)) for t in TASTES],
            }
    return known


def audit_retrospective_literature_hits(
    split_data: Dict[str, Any],
    dms_res: Dict[str, Any],
    trunc_res: Dict[str, Any],
    order_res: Optional[Dict[str, Any]],
    known_map: Dict[str, Dict[str, Any]],
    out_csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Cross-check generated variants (single-point DMS mutants, N<->C reversals,
    exopeptidase truncations) against the curated benchmark corpus (train + test),
    separating held-out test matches from train-set matches and scoring directional
    concordance with documented annotation differences.
    """
    if not known_map:
        return {"n_total_hits": 0, "n_test_hits": 0, "hits": []}

    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    hits: List[Dict[str, Any]] = []
    seen_pairs = set()

    def _record_hit(
        source: str,
        orig_i: int,
        mut_seq: str,
        mutation_str: str,
        pred_d_vec: Sequence[Optional[float]],
    ) -> None:
        wt_s = seqs[orig_i]
        if mut_seq == wt_s or mut_seq not in known_map:
            return
        key = (source, pids[orig_i], mut_seq)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        km = known_map[mut_seq]
        wt_y = [int(v) for v in y[orig_i]]
        mut_y = km["y"]
        flip_events: List[Dict[str, Any]] = []
        for j, t in enumerate(TASTES):
            if mut_y[j] != wt_y[j] and pred_d_vec[j] is not None:
                dy = mut_y[j] - wt_y[j]
                dl = float(pred_d_vec[j])  # type: ignore[arg-type]
                flip_events.append({
                    "taste": t,
                    "true_delta_y": int(dy),
                    "pred_delta_logit": round(dl, 4),
                    "concordant": bool((dy > 0 and dl > 0.0) or (dy < 0 and dl < 0.0)),
                })
        hits.append({
            "source": source,
            "parent_id": pids[orig_i],
            "wt_sequence": wt_s,
            "variant_sequence": mut_seq,
            "mutation": mutation_str,
            "matched_peptide_id": km["peptide_id"],
            "matched_split": km["split"],
            "wt_labels": ",".join(t for j, t in enumerate(TASTES) if wt_y[j] == 1),
            "variant_labels": ",".join(t for j, t in enumerate(TASTES) if mut_y[j] == 1),
            "n_label_flips": len(flip_events),
            "n_concordant_flips": sum(1 for e in flip_events if e["concordant"]),
            "flip_details": flip_events,
        })

    for r in dms_res.get("rule_rows", []):
        orig_i = int(r["orig_idx"])
        wt_s = seqs[orig_i]
        pos = int(r["pos"])
        mut_s = wt_s[:pos] + r["mut_aa"] + wt_s[pos + 1 :]
        if mut_s in known_map:
            _record_hit("dms_single_sub", orig_i, mut_s, f"{r['wt_aa']}{pos + 1}{r['mut_aa']}", r["d_cv"])

    rev_map = (order_res or {}).get("reversals", {}).get("per_peptide_delta_logit", {})
    for pid, t_dict in rev_map.items():
        if pid not in pid_to_idx:
            continue
        orig_i = pid_to_idx[pid]
        rev_s = seqs[orig_i][::-1]
        if rev_s in known_map:
            d_vec = [t_dict.get(t) for t in TASTES]
            _record_hit("sequence_reversal", orig_i, rev_s, "N<->C_reversal", d_vec)

    for traj in trunc_res.get("trajectories", []):
        pid = traj["peptide_id"]
        if pid not in pid_to_idx:
            continue
        orig_i = pid_to_idx[pid]
        t_idx = TASTES.index(traj["taste"])
        for end_k in ("N_cut", "C_cut"):
            for step in traj.get(end_k, []):
                sub_s = step["sequence"]
                if sub_s in known_map:
                    d_vec: List[Optional[float]] = [None] * len(TASTES)
                    d_vec[t_idx] = float(step["delta_logit"])
                    _record_hit(
                        "exopeptidase_truncation",
                        orig_i,
                        sub_s,
                        f"{end_k}_{step['cut_k']}(L{len(sub_s)})",
                        d_vec,
                    )

    hits.sort(key=lambda h: (0 if h["matched_split"] == "test" else 1, -h["n_label_flips"], h["parent_id"]))
    test_hits = [h for h in hits if h["matched_split"] == "test"]
    te_flips = sum(h["n_label_flips"] for h in test_hits)
    te_conc = sum(h["n_concordant_flips"] for h in test_hits)
    all_flips = sum(h["n_label_flips"] for h in hits)
    all_conc = sum(h["n_concordant_flips"] for h in hits)

    if out_csv_path is not None and hits:
        flat_rows = [
            {k: v for k, v in h.items() if k != "flip_details"}
            for h in hits
        ]
        out_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(flat_rows).to_csv(out_csv_path, index=False)

    return {
        "n_total_hits": len(hits),
        "n_test_hits": len(test_hits),
        "n_train_hits": len(hits) - len(test_hits),
        "test_label_flip_events": int(te_flips),
        "test_label_flip_concordant": int(te_conc),
        "test_flip_concordance_rate": round(float(te_conc / te_flips), 4) if te_flips > 0 else None,
        "all_label_flip_events": int(all_flips),
        "all_label_flip_concordant": int(all_conc),
        "all_flip_concordance_rate": round(float(all_conc / all_flips), 4) if all_flips > 0 else None,
        "retrospective_csv": out_csv_path.name if (out_csv_path is not None and hits) else None,
        "hits": hits[:60],
    }


def _enrich_with_ensemble_consensus(
    candidates: List[Dict[str, Any]],
    loaded_ckpts: Optional[Sequence[Dict[str, Any]]],
    encoder: Optional[LiveMultimodalEncoder],
    split_data: Dict[str, Any],
    batch_size: int = 128,
) -> None:
    """
    Score all WT and variant sequences across all 25 individual checkpoints to attach
    wt_prob, variant_prob, 25-checkpoint delta_logit SD, directional consensus (k/25),
    and neural-only (ESM-2 + ChemBERTa with Split-PLR fixed) delta_logit for equal-length edits.
    """
    if not candidates or loaded_ckpts is None or encoder is None:
        return
    fold_matched = split_data.get("split") == "oof"
    pids = split_data["peptide_ids"]
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    folds_all = split_data.get("folds")

    uniq_seqs: List[str] = []
    seq_to_pos: Dict[str, int] = {}
    for rec in candidates:
        for key in ("wt_sequence", "variant_sequence"):
            s = rec[key]
            if s not in seq_to_pos:
                seq_to_pos[s] = len(uniq_seqs)
                uniq_seqs.append(s)

    enc = encoder.encode_sequences(uniq_seqs, batch_size=batch_size)
    seq_folds = None
    if fold_matched and folds_all is not None:
        sf = np.zeros(len(uniq_seqs), dtype=int)
        for rec in candidates:
            pi = pid_to_idx.get(rec["parent_id"], 0)
            f_val = int(folds_all[pi])
            sf[seq_to_pos[rec["wt_sequence"]]] = f_val
            sf[seq_to_pos[rec["variant_sequence"]]] = f_val
        seq_folds = sf

    scored = score_crossavor_bundle(
        loaded_ckpts, enc, folds=seq_folds, fold_matched=fold_matched, return_per_ckpt=True
    )
    probs = scored["probs"]
    logits = scored["logits"]
    per_ck_logits = scored["per_ckpt_logits"]

    eq_indices = [
        idx for idx, rec in enumerate(candidates)
        if len(rec["wt_sequence"]) == len(rec["variant_sequence"])
    ]
    neural_delta_map: Dict[int, np.ndarray] = {}
    if eq_indices:
        var_pos = np.array([seq_to_pos[candidates[idx]["variant_sequence"]] for idx in eq_indices], dtype=int)
        wt_pos = np.array([seq_to_pos[candidates[idx]["wt_sequence"]] for idx in eq_indices], dtype=int)
        ov_eq = {
            "bio16": enc["bio16"][wt_pos],
            "len_feat": enc["len_feat"][wt_pos],
        }
        eq_folds = seq_folds[wt_pos] if seq_folds is not None else None
        neu_sc = score_crossavor_bundle(
            loaded_ckpts, enc, indices=var_pos, folds=eq_folds, fold_matched=fold_matched, overrides=ov_eq
        )["logits"]
        for loc_i, cand_i in enumerate(eq_indices):
            neural_delta_map[cand_i] = neu_sc[loc_i] - logits[wt_pos[loc_i]]

    for idx, rec in enumerate(candidates):
        wi = seq_to_pos[rec["wt_sequence"]]
        vi = seq_to_pos[rec["variant_sequence"]]
        t_idx = TASTES.index(rec["target_taste"])
        d_ck = per_ck_logits[:, vi, t_idx] - per_ck_logits[:, wi, t_idx]
        d_ck = d_ck[np.isfinite(d_ck)]
        mean_dl = float(logits[vi, t_idx] - logits[wi, t_idx])
        sd_dl = float(np.std(d_ck)) if len(d_ck) > 1 else 0.0
        n_ck = int(len(d_ck))
        if mean_dl >= 0.0:
            n_agree = int(np.sum(d_ck > 0.0))
        else:
            n_agree = int(np.sum(d_ck < 0.0))
        rec["wt_prob"] = round(float(probs[wi, t_idx]), 4)
        rec["variant_prob"] = round(float(probs[vi, t_idx]), 4)
        rec["predicted_delta_logit"] = round(mean_dl, 4)
        rec["delta_logit_ckpt_std"] = round(sd_dl, 4)
        rec["ckpt_sign_agreement"] = f"{n_agree}/{n_ck}"
        rec["ckpt_sign_agreement_pct"] = round(100.0 * n_agree / max(n_ck, 1), 1)
        rec["neural_only_delta_logit"] = (
            round(float(neural_delta_map[idx][t_idx]), 4) if idx in neural_delta_map else None
        )
        sec_t = rec.get("secondary_taste")
        if sec_t in TASTES:
            si = TASTES.index(sec_t)
            d_ck_s = per_ck_logits[:, vi, si] - per_ck_logits[:, wi, si]
            d_ck_s = d_ck_s[np.isfinite(d_ck_s)]
            mean_ds = float(logits[vi, si] - logits[wi, si])
            n_ag_s = int(np.sum(d_ck_s > 0.0)) if mean_ds >= 0.0 else int(np.sum(d_ck_s < 0.0))
            rec["secondary_wt_prob"] = round(float(probs[wi, si]), 4)
            rec["secondary_variant_prob"] = round(float(probs[vi, si]), 4)
            rec["secondary_delta_logit"] = round(mean_ds, 4)
            rec["secondary_ckpt_agreement"] = f"{n_ag_s}/{len(d_ck_s)}"


def build_wetlab_hypothesis_panels(
    split_data: Dict[str, Any],
    dms_res: Dict[str, Any],
    trunc_res: Dict[str, Any],
    epist_res: Dict[str, Any],
    out_csv_path: Path,
    order_res: Optional[Dict[str, Any]] = None,
    loaded_ckpts: Optional[Sequence[Dict[str, Any]]] = None,
    encoder: Optional[LiveMultimodalEncoder] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Assemble balanced, strictly novel prospective wet-lab validation cohorts across
    5 mechanistic strategies (isosteric charge ablation, sequence-order reversal,
    exopeptidase minimal cores, epistatic double mutants, and targeted single-mutation
    debittering / taste-class switching) with 25-checkpoint ensemble consensus,
    neural-only decomposition, retrospective literature hit audit, SPPS feasibility
    screen, mandatory safety/IRB disclaimer, and ready-to-export SPPS planning CSV.
    """
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    known_map = _load_known_corpus_map(project_root)
    retro_csv = out_csv_path.parent / "retrospective_literature_hits.csv"
    retro_res = audit_retrospective_literature_hits(
        split_data, dms_res, trunc_res, order_res, known_map=known_map, out_csv_path=retro_csv
    )

    def _is_novel(seq_str: str) -> bool:
        return seq_str not in known_map

    spps_rows: List[Dict[str, Any]] = []

    cohort_isosteric: List[Dict[str, Any]] = []
    iso_by_taste: Dict[str, List[Tuple[float, Dict[str, Any], str]]] = {"umami": [], "sour": [], "salty": []}
    for r in dms_res.get("rule_rows", []):
        pair = (r["wt_aa"], r["mut_aa"])
        orig_i = r["orig_idx"]
        wt_s = seqs[orig_i]
        mut_s = wt_s[: r["pos"]] + r["mut_aa"] + wt_s[r["pos"] + 1 :]
        if not _is_novel(mut_s):
            continue
        if pair in {("E", "Q"), ("D", "N")}:
            if r["y"][1] == 1:
                iso_by_taste["umami"].append((float(r["d_cv"][1]), r, "umami"))
            if r["y"][3] == 1:
                iso_by_taste["sour"].append((float(r["d_cv"][3]), r, "sour"))
        elif pair in {("K", "Q"), ("R", "Q")}:
            if r["y"][4] == 1:
                iso_by_taste["salty"].append((float(r["d_cv"][4]), r, "salty"))
    for tk in iso_by_taste:
        iso_by_taste[tk].sort(key=lambda x: x[0])

    seen_iso = set()
    for round_i in range(4):
        for tk in ("umami", "sour", "salty"):
            for dval, r, target_t in iso_by_taste[tk]:
                orig_i = r["orig_idx"]
                if (orig_i, target_t) in seen_iso or orig_i in seen_iso:
                    continue
                seen_iso.add(orig_i)
                seen_iso.add((orig_i, target_t))
                wt_s = seqs[orig_i]
                mut_s = wt_s[: r["pos"]] + r["mut_aa"] + wt_s[r["pos"] + 1 :]
                rec = {
                    "cohort": "isosteric_charge_ablation",
                    "parent_id": pids[orig_i],
                    "wt_sequence": wt_s,
                    "variant_sequence": mut_s,
                    "is_novel": True,
                    "mutation": f"{r['wt_aa']}{r['pos'] + 1}{r['mut_aa']}",
                    "target_taste": target_t,
                    "secondary_taste": None,
                    "predicted_delta_logit": round(dval, 4),
                    "epistasis_epsilon": None,
                    **_spps_screen(mut_s),
                }
                cohort_isosteric.append(rec)
                spps_rows.append(rec)
                break
            if len(cohort_isosteric) >= 9:
                break
        if len(cohort_isosteric) >= 9:
            break

    cohort_reversal: List[Dict[str, Any]] = []
    wt_probs = dms_res.get("wt_probs_cv")
    wt_logits = dms_res.get("wt_logits_cv")
    indices = dms_res.get("sample_indices", [])
    orig_to_out = {orig_i: out_i for out_i, orig_i in enumerate(indices)}
    rev_map = (order_res or {}).get("reversals", {}).get("per_peptide_delta_logit", {})
    if wt_probs is not None:
        cands_rev = []
        for out_i, orig_i in enumerate(indices):
            s = seqs[orig_i]
            pid = pids[orig_i]
            rev_s = s[::-1]
            if 4 <= len(s) <= 8 and rev_s != s and _is_novel(rev_s):
                t_best = int(np.argmax(wt_probs[out_i]))
                if y[orig_i, t_best] == 1 and wt_probs[out_i, t_best] >= 0.55:
                    t_name = TASTES[t_best]
                    d_rev = rev_map.get(pid, {}).get(t_name)
                    rank_score = abs(float(d_rev)) if d_rev is not None else float(wt_probs[out_i, t_best])
                    cands_rev.append((rank_score, d_rev, orig_i, t_best))
        cands_rev.sort(key=lambda x: -x[0])
        for _rank_s, d_rev, orig_i, t_best in cands_rev[:6]:
            wt_s = seqs[orig_i]
            rev_s = wt_s[::-1]
            rec = {
                "cohort": "sequence_order_reversal",
                "parent_id": pids[orig_i],
                "wt_sequence": wt_s,
                "variant_sequence": rev_s,
                "is_novel": True,
                "mutation": "N<->C_reversal",
                "target_taste": TASTES[t_best],
                "secondary_taste": None,
                "predicted_delta_logit": round(float(d_rev), 4) if d_rev is not None else None,
                "epistasis_epsilon": None,
                **_spps_screen(rev_s),
            }
            cohort_reversal.append(rec)
            spps_rows.append(rec)

    cohort_truncation: List[Dict[str, Any]] = []
    trunc_by_taste: Dict[str, List[Dict[str, Any]]] = {t: [] for t in TASTES}
    for traj in trunc_res.get("trajectories", []):
        core = traj.get("minimal_active_core")
        if core is not None and core["length"] < traj["length"] and _is_novel(core["sequence"]):
            trunc_by_taste[traj["taste"]].append(traj)
    seen_tr = set()
    for round_i in range(3):
        for t in TASTES:
            for traj in trunc_by_taste[t]:
                if (traj["peptide_id"], t) in seen_tr:
                    continue
                seen_tr.add((traj["peptide_id"], t))
                core = traj["minimal_active_core"]
                rec = {
                    "cohort": "exopeptidase_minimal_core",
                    "parent_id": traj["peptide_id"],
                    "wt_sequence": traj["sequence"],
                    "variant_sequence": core["sequence"],
                    "is_novel": True,
                    "mutation": f"truncate_L{traj['length']}_to_L{core['length']}",
                    "target_taste": traj["taste"],
                    "secondary_taste": None,
                    "predicted_delta_logit": core["delta_logit"],
                    "epistasis_epsilon": None,
                    **_spps_screen(core["sequence"]),
                }
                cohort_truncation.append(rec)
                spps_rows.append(rec)
                break
            if len(cohort_truncation) >= 10:
                break
        if len(cohort_truncation) >= 10:
            break

    cohort_epistasis: List[Dict[str, Any]] = []
    seen_ep = set()
    for pr in epist_res.get("top_pairs", []):
        key_ep = (pr["peptide_id"], pr["taste"])
        if key_ep in seen_ep:
            continue
        s = pr["sequence"]
        pa, pb = pr["pos_a"] - 1, pr["pos_b"] - 1
        aa_a = "G" if s[pa] == "A" else "A"
        aa_b = "G" if s[pb] == "A" else "A"
        mut_s = s[:pa] + aa_a + s[pa + 1 : pb] + aa_b + s[pb + 1 :]
        if not _is_novel(mut_s):
            continue
        seen_ep.add(key_ep)
        rec = {
            "cohort": "epistatic_double_mutant",
            "parent_id": pr["peptide_id"],
            "wt_sequence": s,
            "variant_sequence": mut_s,
            "is_novel": True,
            "mutation": f"{pr['aa_a']}{pr['pos_a']}{aa_a}+{pr['aa_b']}{pr['pos_b']}{aa_b}",
            "target_taste": pr["taste"],
            "secondary_taste": None,
            "predicted_delta_logit": pr["delta_double"],
            "epistasis_epsilon": pr["epistasis_epsilon"],
            **_spps_screen(mut_s),
        }
        cohort_epistasis.append(rec)
        spps_rows.append(rec)
        if len(cohort_epistasis) >= 8:
            break

    cohort_switch: List[Dict[str, Any]] = []
    if wt_probs is not None and wt_logits is not None:
        debitter_cands: List[Tuple[float, Dict[str, Any], str]] = []
        switch_by_pair: Dict[Tuple[int, int], List[Tuple[float, Dict[str, Any], str]]] = {}

        for r in dms_res.get("rule_rows", []):
            orig_i = int(r["orig_idx"])
            out_i = orig_to_out.get(orig_i)
            if out_i is None:
                continue
            wt_s = seqs[orig_i]
            pos = int(r["pos"])
            mut_s = wt_s[:pos] + r["mut_aa"] + wt_s[pos + 1 :]
            if not _is_novel(mut_s):
                continue
            wt_lg = wt_logits[out_i]
            d_cv = np.asarray(r["d_cv"], dtype=np.float64)
            mut_lg = wt_lg + d_cv
            mut_pr = 1.0 / (1.0 + np.exp(-np.clip(mut_lg, -30.0, 30.0)))

            if (
                r["y"][0] == 1
                and float(wt_probs[out_i, 0]) >= 0.50
                and d_cv[0] <= -1.0
                and float(mut_pr[0]) < 0.50
                and float(mut_pr[1]) >= 0.50
                and d_cv[1] >= -0.25
            ):
                score_db = float(-d_cv[0] + max(0.0, d_cv[1]))
                debitter_cands.append((score_db, r, mut_s))

            for src_j in range(len(TASTES)):
                if r["y"][src_j] != 1 or float(wt_probs[out_i, src_j]) < 0.50:
                    continue
                if d_cv[src_j] > -0.8 or float(mut_pr[src_j]) >= 0.50:
                    continue
                for dst_j in range(len(TASTES)):
                    if dst_j == src_j or r["y"][dst_j] == 1 or float(wt_probs[out_i, dst_j]) >= 0.50:
                        continue
                    if d_cv[dst_j] >= 0.8 and float(mut_pr[dst_j]) >= 0.50:
                        sw_score = float(d_cv[dst_j] - d_cv[src_j])
                        switch_by_pair.setdefault((src_j, dst_j), []).append((sw_score, r, mut_s))

        debitter_cands.sort(key=lambda x: -x[0])
        seen_sw_parents = set()
        for _sc, r, mut_s in debitter_cands:
            orig_i = int(r["orig_idx"])
            if orig_i in seen_sw_parents:
                continue
            seen_sw_parents.add(orig_i)
            rec = {
                "cohort": "debittering_umami_preserve",
                "parent_id": pids[orig_i],
                "wt_sequence": seqs[orig_i],
                "variant_sequence": mut_s,
                "is_novel": True,
                "mutation": f"{r['wt_aa']}{r['pos'] + 1}{r['mut_aa']}",
                "target_taste": "bitter",
                "secondary_taste": "umami",
                "predicted_delta_logit": round(float(r["d_cv"][0]), 4),
                "epistasis_epsilon": None,
                **_spps_screen(mut_s),
            }
            cohort_switch.append(rec)
            spps_rows.append(rec)
            if len(cohort_switch) >= 6:
                break

        for pair_k in switch_by_pair:
            switch_by_pair[pair_k].sort(key=lambda x: -x[0])
        sorted_pairs = sorted(switch_by_pair.keys(), key=lambda pk: -switch_by_pair[pk][0][0])
        added_sw = 0
        for round_i in range(2):
            for src_j, dst_j in sorted_pairs:
                for _sc, r, mut_s in switch_by_pair[(src_j, dst_j)]:
                    orig_i = int(r["orig_idx"])
                    if orig_i in seen_sw_parents:
                        continue
                    seen_sw_parents.add(orig_i)
                    rec = {
                        "cohort": "taste_class_switch",
                        "parent_id": pids[orig_i],
                        "wt_sequence": seqs[orig_i],
                        "variant_sequence": mut_s,
                        "is_novel": True,
                        "mutation": f"{r['wt_aa']}{r['pos'] + 1}{r['mut_aa']}",
                        "target_taste": TASTES[dst_j],
                        "secondary_taste": TASTES[src_j],
                        "predicted_delta_logit": round(float(r["d_cv"][dst_j]), 4),
                        "epistasis_epsilon": None,
                        **_spps_screen(mut_s),
                    }
                    cohort_switch.append(rec)
                    spps_rows.append(rec)
                    added_sw += 1
                    break
                if added_sw >= 6:
                    break
            if added_sw >= 6:
                break

    _enrich_with_ensemble_consensus(spps_rows, loaded_ckpts=loaded_ckpts, encoder=encoder, split_data=split_data)

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(spps_rows).to_csv(out_csv_path, index=False)

    high_cons = sum(1 for r in spps_rows if float(r.get("ckpt_sign_agreement_pct", 0.0)) >= 80.0)
    unanimous = sum(1 for r in spps_rows if float(r.get("ckpt_sign_agreement_pct", 0.0)) >= 99.9)

    return {
        "disclaimer": (
            "All prospective peptide candidates are strictly novel computational hypotheses "
            "(verified absent from train and test sets) requiring food-grade SPPS synthesis, "
            "analytical HPLC/MS purity verification, and institutional IRB-approved sensory "
            "protocols (or heterologous receptor assays) prior to any human tasting."
        ),
        "n_total_candidates": len(spps_rows),
        "n_high_consensus_ge80pct": int(high_cons),
        "n_unanimous_25of25": int(unanimous),
        "spps_csv": out_csv_path.name,
        "retrospective_validation": retro_res,
        "cohorts": {
            "isosteric_charge_ablation": cohort_isosteric,
            "sequence_order_reversal": cohort_reversal,
            "exopeptidase_minimal_core": cohort_truncation,
            "epistatic_double_mutant": cohort_epistasis,
            "debittering_and_taste_switch": cohort_switch,
        },
    }
