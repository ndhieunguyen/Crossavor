#!/usr/bin/env python3
"""Automated verification and audit suite for Crossavor."""

import ast
import importlib.util
import os
import re
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity
from src.models.crossavor import (
    BIO16_COLS,
    ELECTRO_SLICE,
    FUSION_MODES,
    HYDRO_SLICE,
    linear_cka_similarity,
    scale_invariant_frob_overlap,
)
from src.models.crossavor_splitplr import (
    CONV130_COLS,
    CrossavorSplitPLRModel,
    WeightedCalibratedMultiTasteLoss,
    build_conventional_130d_matrix,
)
from src.training.engine import build_warmup_cosine_scheduler


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_01_dataset_references_features_baselines():
    verify_dataset_integrity(PROJECT_ROOT, require_test=True)
    symlinks = [p for p in PROJECT_ROOT.rglob("*") if ".git" not in p.parts and p.is_symlink()]
    assert not symlinks, f"Repository must be self-contained (found symlinks: {symlinks[:5]})"

    for rel in (
        "references/TastepepAI/Input_taste_peptides.fasta",
        "references/Pep-Taste-Predictor/AIML.xlsx",
        "references/Auto_Taste_ML/Example/Data/All_Taste_Peptides_with_single_taste.csv",
        "features/tyche_k9_smiles_mapping.json",
    ):
        assert (PROJECT_ROOT / rel).exists(), f"Missing required file: {rel}"

    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "datasets/test.csv")
    tr_ids = train_df["peptide_id"].values.astype(str)
    te_ids = test_df["peptide_id"].values.astype(str)
    assert len(tr_ids) == 947 and len(te_ids) == 166

    checked_caches = 0
    for fname in (
        "esm2_t12_35m_unpooled_tokens.npz",
        "chemberta_mtr_unpooled_tokens.npz",
        "chemberta_tyche_k9_unpooled_tokens.npz",
        "esm2_t12_35m_lora_prefix_l10.npz",
        "chemberta_mtr_lora_prefix_l1.npz",
        "chemberta_tyche_k9_lora_prefix_l1.npz",
        "pep_taste_predictor_features_432d.npz",
    ):
        fpath = PROJECT_ROOT / "features" / fname
        if fpath.exists():
            with np.load(fpath, allow_pickle=True) as d:
                assert np.array_equal(d["train_ids"].astype(str), tr_ids), f"train_ids mismatch in {fname}"
                assert np.array_equal(d["test_ids"].astype(str), te_ids), f"test_ids mismatch in {fname}"
            checked_caches += 1

    baselines_dir = PROJECT_ROOT / "results/baselines"
    checked_baselines = False
    if (baselines_dir / "pep_taste_predictor").exists() and (baselines_dir / "fart_finetuned").exists():
        rep = _load_module("s06", "script/06_compile_report.py")
        baselines = rep.load_baselines(baselines_dir, train_df, test_df)
        assert "pep_taste_predictor" in baselines and "fart_finetuned" in baselines
        assert abs(baselines["pep_taste_predictor"]["test_metrics"]["macro_auprc"] - 0.5475) < 1e-4
        checked_baselines = True

    print(
        f"  [PASS 1/12] Dataset integrity, upstream references & 0 symlinks verified "
        f"(caches checked: {checked_caches}/7; baselines checked: {checked_baselines})."
    )


def test_02_conv130_and_bio16_schema():
    assert len(BIO16_COLS) == 16
    assert BIO16_COLS[HYDRO_SLICE] == ["gravy", "aromaticity"]
    assert BIO16_COLS[ELECTRO_SLICE] == ["charge", "pI"]
    assert len(CONV130_COLS) == 130

    from src.features.rich_chem import extract_length_gate_features, extract_rich_chem_88

    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv").head(8)
    s03 = _load_module("s03", "script/03_extract_features.py")
    bio432_names = list(s03.PEP_TASTE_PREDICTOR_FEATURE_NAMES)
    bio16_idx = [bio432_names.index(c) for c in BIO16_COLS]
    bio432_sample = np.vstack([s03.extract_pep_432d(s) for s in train_df["sequence"].astype(str)])
    bio16_sample = bio432_sample[:, bio16_idx].astype(np.float32)

    rich88, _ = extract_rich_chem_88(train_df)
    rich104 = np.hstack([bio16_sample, rich88]).astype(np.float32)
    X_conv, cont_idx, bin_idx = build_conventional_130d_matrix(rich104, train_df["sequence"].astype(str).tolist())
    len_feat = extract_length_gate_features(train_df)
    assert X_conv.shape == (8, 130) and np.all(np.isfinite(X_conv))
    assert len_feat.shape == (8, 4) and np.all(np.isfinite(len_feat))
    assert len(cont_idx) == 78 and len(bin_idx) == 52
    assert sorted(cont_idx + bin_idx) == list(range(130))
    print("  [PASS 2/12] 130-d PhysChem schema (78 continuous + 52 binary) & BIO16 slices verified.")


def test_03_png_only_figures():
    for rel in ("src/reporting/performance_figures.py", "src/interpretability/figures.py"):
        txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert ".svg" not in txt, f"SVG output still referenced in {rel}"
    print("  [PASS 3/12] PNG-only figure export (0 SVG references) verified.")


def test_04_scale_and_rotation_invariance():
    torch.manual_seed(7)
    ws = [torch.randn(64, 128) for _ in range(3)]
    ov1 = scale_invariant_frob_overlap(ws)
    ov2 = scale_invariant_frob_overlap([w * 10.0 for w in ws])
    assert 0.0 <= ov1.item() <= 1.0 + 1e-6 and abs(ov1.item() - ov2.item()) < 1e-5

    for da, db in ((64, 192), (256, 64), (128, 128)):
        ha, hb = torch.randn(32, da), torch.randn(32, db)
        qa, _ = torch.linalg.qr(torch.randn(da, da))
        qb, _ = torch.linalg.qr(torch.randn(db, db))
        cka1 = linear_cka_similarity(ha, hb)
        cka2 = linear_cka_similarity(5.5 * (ha @ qa), 0.2 * (hb @ qb))
        assert 0.0 <= cka1.item() <= 1.0 + 1e-5 and abs(cka1.item() - cka2.item()) < 1e-5
    print("  [PASS 4/12] Scale-invariant Frobenius overlap & Linear CKA invariances verified.")


def test_05_optuna_search_space_and_anchors():
    s05 = _load_module("s05", "script/05_train_crossavor.py")
    anchors = s05.build_warm_start_anchors(s05.DEFAULT_BASE_HP)
    assert len(anchors) == 4
    for anc in anchors:
        assert 2.5e-5 <= anc["lr"] <= 7.0e-5
        assert 1.0e-4 <= anc["weight_decay"] <= 2.0e-3
        assert 0.0 <= anc["cluster_alpha"] <= 0.30

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=42))
    for _ in range(25):
        t = study.ask()
        hp = s05.suggest_hp(t, s05.DEFAULT_BASE_HP)
        assert 2.5e-5 <= hp["lr"] <= 7.0e-5
        assert 36 <= hp["epochs"] <= 54
        assert 0.20 <= hp["plr_sigma"] <= 0.50
        assert 0.18 <= hp["la_tau_salty"] <= 0.48
        assert 0.0 <= hp["cluster_alpha"] <= 0.30
        study.tell(t, 0.5)
    print("  [PASS 5/12] 16-D Optuna search bounds & warm-start anchors verified.")


def test_06_optimizer_coverage_and_no_batchnorm():
    s05 = _load_module("s05", "script/05_train_crossavor.py")
    cont_idx = list(range(78))
    bin_idx = list(range(78, 130))
    m = CrossavorSplitPLRModel(
        hp=dict(s05.DEFAULT_BASE_HP),
        cont_idx=cont_idx,
        bin_idx=bin_idx,
        pep_dim=480,
        mol_dim=384,
        len_dim=4,
    )
    for mod in m.modules():
        assert not isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))

    pgs = [
        {"params": m.other_trainable_parameters(), "lr": 5e-5, "weight_decay": 1e-3},
        {"params": m.gate_parameters(), "lr": 5e-4, "weight_decay": 0.0},
        {"params": m.lora_parameters(), "lr": 2e-5, "weight_decay": 1e-3},
    ]
    opt = torch.optim.AdamW(pgs)
    opt_ids = [id(p) for g in opt.param_groups for p in g["params"]]
    mod_ids = [id(p) for p in m.parameters() if p.requires_grad]
    frozen_ids = {id(p) for p in m.parameters() if not p.requires_grad}
    assert len(opt_ids) == len(set(opt_ids)) and set(opt_ids) == set(mod_ids)
    assert len(set(opt_ids) & frozen_ids) == 0 and len(frozen_ids) > 0
    print("  [PASS 6/12] 3-group AdamW coverage (100% trainable), 0 frozen leaks & 0 BatchNorm verified.")


def test_07_nan_proof_losses_ranking_and_warmup():
    torch.manual_seed(1)
    y_mix = torch.randint(0, 2, (16, 5)).float()
    y_zero = torch.zeros(16, 5)
    y_one = torch.ones(16, 5)
    w_sample = torch.linspace(0.5, 1.5, 16)
    pos_counts = torch.tensor([300.0, 400.0, 120.0, 150.0, 110.0])
    untied_w = [1.0, 1.0, 1.2, 1.4, 1.1]

    for rl in (0.0, 0.22):
        crit = WeightedCalibratedMultiTasteLoss(
            loss_type="la_bce",
            pos_counts=pos_counts,
            n_samples=758,
            la_tau=0.95,
            la_tau_vec=[0.95, 0.95, 0.69, 0.95, 0.22],
            taste_weights=untied_w,
            rank_lambda=rl,
            rank_beta=1.5,
            neg_smooth=0.001,
        )
        for y in (y_mix, y_zero, y_one):
            for scale in (0.0, 1.0, 50.0):
                logits = (torch.randn(16, 5) * scale).requires_grad_(True)
                loss = crit(logits, y, sample_w=w_sample)
                assert torch.isfinite(loss)
                loss.backward()
                assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))

    crit_top = WeightedCalibratedMultiTasteLoss(
        loss_type="la_bce", pos_counts=pos_counts, n_samples=758, rank_lambda=1.0, rank_beta=1.5
    )
    y_pair = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.float32)
    l_hard_neg = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [2.5, 0.0, 0.0, 0.0, 0.0], [-4.0, -4.0, -4.0, -4.0, -4.0]])
    l_easy_neg = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0, 0.0], [-4.0, -4.0, -4.0, -4.0, -4.0]])
    assert crit_top._pairwise_ranking_loss(l_hard_neg, y_pair).item() > crit_top._pairwise_ranking_loss(l_easy_neg, y_pair).item()

    dummy = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(dummy.parameters(), lr=1e-4)
    sched = build_warmup_cosine_scheduler(opt, total_steps=100, base_lr=1e-4, warmup_frac=0.10, eta_min=1e-6)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9] and abs(lrs[9] - 1e-4) < 1e-10 and lrs[-1] < 2e-6
    print("  [PASS 7/12] NaN-proof WeightedCalibratedMultiTasteLoss, pairwise ranking & warmup-cosine LR verified.")


def test_08_fusion_modes_modality_ablations_and_results_layout():
    s05 = _load_module("s05", "script/05_train_crossavor.py")
    s05c = _load_module("s05c", "script/05c_run_ablations.py")

    assert set(FUSION_MODES) == {"concat", "bilinear", "gated", "cross_attn"}
    assert len(s05c.ABLATION_SPECS) == 11, f"Expected 11 controlled CV ablation arms, got {len(s05c.ABLATION_SPECS)}"

    if (PROJECT_ROOT / "results/crossavor_concat/results.json").exists():
        assert (PROJECT_ROOT / "results/crossavor_concat/test_probs.npy").exists()
        for fusion_arm in ("crossavor_bilinear", "crossavor_gated", "crossavor_cross_attn"):
            assert not (PROJECT_ROOT / "results" / fusion_arm).exists(), f"{fusion_arm} should live in results/ablations/"

    B = 4
    p_pre = torch.randn(B, 10, 480)
    p_msk = torch.ones(B, 10, dtype=torch.int8)
    p_msk[:, 7:] = 0
    m_pre = torch.randn(B, 20, 384)
    m_msk = torch.ones(B, 20, dtype=torch.int8)
    m_msk[:, 15:] = 0
    conv = torch.randn(B, 130)
    lfeat = torch.randn(B, 4)
    y = torch.randint(0, 2, (B, 5)).float()
    cont_idx, bin_idx = list(range(78)), list(range(78, 130))

    configs = [{"fusion_mode": fm} for fm in ("concat", "bilinear", "gated", "cross_attn")] + [
        {"use_pep": True, "use_mol": False, "use_physchem": False, "use_length_gate": False},
        {"use_pep": False, "use_mol": True, "use_physchem": False, "use_length_gate": False},
        {"use_pep": False, "use_mol": False, "use_physchem": True, "use_length_gate": False},
        {"use_pep": True, "use_mol": True, "use_physchem": False},
        {"use_pep": True, "use_mol": False, "use_physchem": True},
        {"use_pep": False, "use_mol": True, "use_physchem": True},
    ]
    for ov in configs:
        hp = {**s05.DEFAULT_BASE_HP, **ov}
        model = CrossavorSplitPLRModel(hp=hp, cont_idx=cont_idx, bin_idx=bin_idx, pep_dim=480, mol_dim=384, len_dim=4)
        logits = model(
            pep_prefix=p_pre, pep_mask=p_msk, mol_prefix=m_pre, mol_mask=m_msk, conv_emb=conv, len_feat=lfeat
        )
        assert logits.shape == (B, 5) and torch.all(torch.isfinite(logits)), f"Bad logits for {ov}"
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y) + 0.05 * model.get_ortho_loss()
        loss.backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad for {ov}"
    print("  [PASS 8/12] All 4 fusion modes, 6 modality ablation subsets & 11-arm registry verified.")


def test_09_locked_checkpoint_parity_and_exact_metrics():
    s06 = _load_module("s06", "script/06_compile_report.py")

    rng = np.random.default_rng(99)
    yt = rng.integers(0, 2, size=(166, 5))
    yp = rng.random((166, 5))
    for j in range(5):
        assert abs(s06._fast_ap(yt[:, j], yp[:, j]) - average_precision_score(yt[:, j], yp[:, j])) < 1e-12
        assert abs(s06._fast_roc_auc(yt[:, j], yp[:, j]) - roc_auc_score(yt[:, j], yp[:, j])) < 1e-12
        pred = (yp[:, j] >= 0.5).astype(int)
        assert abs(s06._fast_mcc(yt[:, j], pred) - matthews_corrcoef(yt[:, j], pred)) < 1e-12

    ckpt_dir = PROJECT_ROOT / "results/crossavor_concat"
    feat_ready = (PROJECT_ROOT / "features/esm2_t12_35m_lora_prefix_l10.npz").exists()
    if (ckpt_dir / "test_probs.npy").exists() and feat_ready:
        from src.interpretability.core import load_crossavor_ensemble, load_split_data, score_crossavor_bundle

        split = load_split_data("test", project_root=PROJECT_ROOT)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ensemble = load_crossavor_ensemble(ckpt_dir, device=dev)
        assert len(ensemble) == 25
        idx = None if dev.type == "cuda" else np.arange(12)
        probs_live = score_crossavor_bundle(ensemble, split, indices=idx, batch_size=64)["probs"]
        probs_saved = np.load(ckpt_dir / "test_probs.npy")
        probs_ref = probs_saved if idx is None else probs_saved[idx]
        max_diff = float(np.max(np.abs(probs_live - probs_ref)))
        assert max_diff < 1e-5, f"Live 25-checkpoint test parity exceeded 1e-5: {max_diff}"
        print(f"  [PASS 9/12] Live 25-ckpt ensemble parity (max |Δp| = {max_diff:.2e} < 1e-5) & exact metrics (<1e-12) verified.")
    else:
        print("  [PASS 9/12] Exact fast metrics (<1e-12) verified (checkpoint parity skipped; results/ or features/*.npz absent).")


def test_10_zero_test_leakage_isolation():
    for rel in ("script/05_train_crossavor.py", "script/05c_run_ablations.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    docstrings.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                assert "test.csv" not in node.value, f"CV trainer {rel} references test.csv in executable code!"
        code_body = src.split("def main", 1)[1]
        assert "load_test=True" not in code_body, f"CV trainer {rel} enables load_test=True!"

    if (PROJECT_ROOT / "results/crossavor_concat").exists():
        s06 = _load_module("s06", "script/06_compile_report.py")
        discovered = sorted(p.name for p in s06._discover_experiment_dirs(PROJECT_ROOT / "results"))
        assert "crossavor_concat" in discovered, f"Unexpected report discovery: {discovered}"
    print("  [PASS 10/12] Zero-test-leakage isolation in CV trainers verified.")


def test_11_portability_and_structured_launchers():
    expected_bash = {
        "01_prepare_data_and_features.sh",
        "02_train_baselines.sh",
        "03_train_crossavor.sh",
        "04_run_ablations.sh",
        "05_run_interpretability.sh",
        "06_compile_reports.sh",
    }
    actual_bash = {p.name for p in (PROJECT_ROOT / "bash").glob("*.sh")}
    assert actual_bash == expected_bash, f"Unexpected bash scripts: {actual_bash}"

    bad_home, bad_sbatch = [], []
    targets = [PROJECT_ROOT / "README.md"]
    for d in ("src", "script", "bash", "tests", "datasets"):
        if (PROJECT_ROOT / d).exists():
            targets.extend(
                sorted(
                    p for p in (PROJECT_ROOT / d).rglob("*")
                    if p.is_file() and p.suffix in (".py", ".sh", ".md", ".json")
                )
            )
    for p in targets:
        if p.name == "test_crossavor.py":
            continue
        for lineno, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            if "/home/" in ln:
                bad_home.append(f"{p.relative_to(PROJECT_ROOT)}:{lineno}: {ln.strip()}")
            if "#SBATCH" in ln:
                bad_sbatch.append(f"{p.relative_to(PROJECT_ROOT)}:{lineno}: {ln.strip()}")
    assert not bad_home, "Hardcoded /home/ paths found:\n" + "\n".join(bad_home)
    assert not bad_sbatch, "Forbidden #SBATCH lines found:\n" + "\n".join(bad_sbatch)
    print("  [PASS 11/12] Portable bash/01..06 launchers verified (0 /home/ paths, 0 #SBATCH).")


def test_12_clean_publication_hygiene():
    ver_pat = re.compile(r"\b[vV][0-9]+(?:_[0-9]+)?\b")
    hash_pat = re.compile(r"sha[-_ ]?256|sha[-_ ]?1|sha[-_ ]?512|checksum|hashlib|md5|hexdigest|cryptographic|\bhash", re.I)
    internal_pat = re.compile(r"Antigravity|Claude")

    bad_ver, bad_hash, bad_internal = [], [], []
    targets = [PROJECT_ROOT / "README.md"]
    for d in ("src", "script", "bash", "tests", "datasets"):
        if (PROJECT_ROOT / d).exists():
            targets.extend(
                sorted(
                    p for p in (PROJECT_ROOT / d).rglob("*")
                    if p.is_file() and p.suffix in (".py", ".sh", ".md", ".json")
                )
            )
    for p in targets:
        if p.name == "test_crossavor.py":
            continue
        for lineno, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            if ver_pat.search(ln):
                bad_ver.append(f"{p.relative_to(PROJECT_ROOT)}:{lineno}: {ln.strip()}")
            if "PYTHONHASHSEED" not in ln and hash_pat.search(ln):
                bad_hash.append(f"{p.relative_to(PROJECT_ROOT)}:{lineno}: {ln.strip()}")
            if internal_pat.search(ln):
                bad_internal.append(f"{p.relative_to(PROJECT_ROOT)}:{lineno}: {ln.strip()}")
    assert not bad_ver, "Internal version tags found:\n" + "\n".join(bad_ver[:20])
    assert not bad_hash, "Hash/checksum/SHA references found:\n" + "\n".join(bad_hash[:20])
    assert not bad_internal, "Internal tool references found:\n" + "\n".join(bad_internal[:20])
    print("  [PASS 12/12] Publication hygiene verified (0 version tags, 0 hash/SHA refs, 0 internal tool tags).")


def main():
    print("=" * 80)
    print("CROSSAVOR AUTOMATED VERIFICATION & AUDIT SUITE")
    print("=" * 80)
    test_01_dataset_references_features_baselines()
    test_02_conv130_and_bio16_schema()
    test_03_png_only_figures()
    test_04_scale_and_rotation_invariance()
    test_05_optuna_search_space_and_anchors()
    test_06_optimizer_coverage_and_no_batchnorm()
    test_07_nan_proof_losses_ranking_and_warmup()
    test_08_fusion_modes_modality_ablations_and_results_layout()
    test_09_locked_checkpoint_parity_and_exact_metrics()
    test_10_zero_test_leakage_isolation()
    test_11_portability_and_structured_launchers()
    test_12_clean_publication_hygiene()
    print("=" * 80)
    print("ALL 12/12 AUDIT CHECKS PASSED WITH ZERO ERRORS!")
    print("=" * 80)


if __name__ == "__main__":
    main()
