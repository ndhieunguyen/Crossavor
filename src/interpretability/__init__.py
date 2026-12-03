"""
src/interpretability
Multimodal Interpretability and Mechanistic Audit Suite for Crossavor

Supports split-isolated OOF and held-out test analysis, multi-stream gradient
attributions, multimodal in-silico mutagenesis, representation audits,
prospective hypothesis panels, and cnsplots figures (300-DPI PNG).
"""

from src.interpretability.attributions import (
    run_adebayo_sanity_checks,
    run_bio16_attribution_and_permutation,
    run_chemberta_attributions,
    run_cross_stream_random_direction_null,
    run_esm2_attributions,
    verify_pre_attribution_assertions,
)
from src.interpretability.core import (
    ComparatorSuite,
    LiveMultimodalEncoder,
    forward_ckpt_tensor,
    load_crossavor_ensemble,
    load_split_data,
    resolve_model_dir,
    score_crossavor_bundle,
)
from src.interpretability.figures import (
    compile_interpretability_report,
    generate_all_interpretability_figures,
    render_per_sample_gallery,
)
from src.interpretability.hypotheses import (
    build_wetlab_hypothesis_panels,
    run_exopeptidase_truncations,
    run_pairwise_epistasis_scan,
)
from src.interpretability.mechanics import (
    build_claims_ledger,
    run_cross_stream_perturbation_consistency,
    run_label_permutation_null,
    run_modality_attribution_and_shapley,
    run_representation_geometry_audit,
    run_terminal_chemistry_counterfactuals,
    run_architecture_mechanics_audit,
)
from src.interpretability.mutagenesis import (
    evaluate_behavioral_rules,
    evaluate_matched_pairs_and_anagrams,
    evaluate_stratified_performance,
    run_checkpoint_attribution_stability,
    run_dms_comparator_and_context_analysis,
    run_full_multimodal_dms,
    run_ig_to_dms_faithfulness,
    run_isosteric_charge_scan,
    run_sequence_order_controls,
    run_targeted_oof_rules_suite,
    select_oof_exemplar_logos,
)

__all__ = [
    "ComparatorSuite",
    "LiveMultimodalEncoder",
    "forward_ckpt_tensor",
    "load_crossavor_ensemble",
    "load_split_data",
    "resolve_model_dir",
    "score_crossavor_bundle",
    "verify_pre_attribution_assertions",
    "run_bio16_attribution_and_permutation",
    "run_chemberta_attributions",
    "run_esm2_attributions",
    "run_cross_stream_random_direction_null",
    "run_adebayo_sanity_checks",
    "run_full_multimodal_dms",
    "run_targeted_oof_rules_suite",
    "run_isosteric_charge_scan",
    "run_sequence_order_controls",
    "evaluate_matched_pairs_and_anagrams",
    "evaluate_behavioral_rules",
    "run_ig_to_dms_faithfulness",
    "run_checkpoint_attribution_stability",
    "run_dms_comparator_and_context_analysis",
    "select_oof_exemplar_logos",
    "evaluate_stratified_performance",
    "run_modality_attribution_and_shapley",
    "run_label_permutation_null",
    "run_representation_geometry_audit",
    "run_terminal_chemistry_counterfactuals",
    "run_cross_stream_perturbation_consistency",
    "run_architecture_mechanics_audit",
    "build_claims_ledger",
    "run_exopeptidase_truncations",
    "run_pairwise_epistasis_scan",
    "build_wetlab_hypothesis_panels",
    "generate_all_interpretability_figures",
    "render_per_sample_gallery",
    "compile_interpretability_report",
]
