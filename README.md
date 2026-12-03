# Crossavor

Source code and benchmark files for **Crossavor**, a PyTorch pipeline for five-taste peptide classification (bitter, umami, sweet, sour, and salty).

> **Checkpoints & generated outputs:** Saved model weights (`results/`) and compiled summary files (`report/`) are not tracked in Git and will be distributed separately upon publication. All benchmark tables, feature extractors, training launchers, ablation scripts, interpretability workflows, and locked SMILES view tables needed to run the pipeline from scratch are provided here.

## Environment Setup

Tested with Python 3.10 and PyTorch 2.5.1 (CUDA 12.1). A CUDA-enabled GPU is recommended.

```bash
git clone https://github.com/cbbl-skku-org/Crossavor.git
cd Crossavor

conda create -n crossavor python=3.10 -y
conda activate crossavor
pip install -r requirements.txt
```

Pretrained backbone checkpoints (`facebook/esm2_t12_35M_UR50D`, `DeepChem/ChemBERTa-77M-MTR`, and `FartLabs/FART_Augmented`) are fetched automatically via Hugging Face on first execution.

## Reproducing the Pipeline

All launchers in `bash/` use relative paths and default to one GPU (`DEVICE=cuda:0`). On multi-GPU hosts, pass `NUM_GPUS=2` to parallelize ablation and interpretability jobs.

```bash
# 1. Check dataset integrity and build multimodal feature & prefix caches
#    (Pass REBUILD_DATA=1 to regenerate datasets/*.csv from references/)
bash bash/01_prepare_data_and_features.sh

# 2. Run baseline models and zero-shot audit
bash bash/02_train_baselines.sh

# 3. Train Crossavor (concat) via CV Optuna search + 5-seed verification
#    Pass EVAL_TEST=1 to run the single-use held-out test evaluation
#    (Or pass PARAMS_FROM="configs/crossavor_concat.json" to retrain directly with locked hyperparameters)
FUSION_MODES="concat" EVAL_TEST=1 bash bash/03_train_crossavor.sh

#    (Optional) Run alternative fusion variants
FUSION_MODES="bilinear,gated,cross_attn" EVAL_TEST=1 bash bash/03_train_crossavor.sh

# 4. Run controlled CV ablations and modality Shapley analysis
bash bash/04_run_ablations.sh

# 5. Run perturbation, attribution, and candidate-screening analyses
bash bash/05_run_interpretability.sh

# 6. Compile summary tables, bootstrap statistics, and diagnostic plots
bash bash/06_compile_reports.sh
```

## Inference with Released Checkpoints

Place the 25 released `.pt` weights in `results/crossavor_concat/checkpoints/` and run standalone predictions without precomputing `.npz` caches:

```bash
# Evaluate directly on the held-out benchmark split
python script/predict.py --input_csv datasets/test.csv --evaluate --output_csv test_predictions.csv

# Predict arbitrary 2-16 residue oligopeptide sequences
python script/predict.py --sequences GLY GDY VPP
```

## Verification Tests

Run the built-in test script to verify dataset integrity, feature dimensions, model forward/backward passes, loss stability, fold isolation, and launcher portability:

```bash
python tests/test_crossavor.py
```

Checks that require generated feature caches (`features/*.npz`) or trained weights (`results/`) activate automatically once those outputs exist and are skipped beforehand.

## Directory Structure

```text
Crossavor/
├── bash/                  # Shell entry points (01-06)
├── configs/               # Locked Crossavor fusion hyperparameter files
├── datasets/              # Benchmark CSVs, manifest, and split protocol
├── features/              # Randomized SMILES lookup table (cached .npz written here)
├── references/            # Upstream public data files and licenses
├── script/                # Numbered workflow scripts (01-07) and predict.py
├── src/
│   ├── data/              # Integrity checks and SMILES view generation
│   ├── features/          # Sequence, molecular, and physicochemical extractors
│   ├── models/            # Network modules, LoRA blocks, fusions, and FART wrapper
│   ├── training/          # Fold-isolated loaders, Optuna trainer, and metrics
│   ├── interpretability/  # Mutagenesis, gradient attribution, Shapley, and lead filters
│   └── reporting/         # Summary and calibration plotting utilities
├── tests/                 # Automated verification suite
├── requirements.txt       # Python dependencies
└── LICENSE                # MIT License
```

## Taste Color Palette

| Taste | Hex | RGB |
| :--- | :--- | :--- |
| Bitter | `#51443E` | `81, 68, 62` |
| Umami | `#A66B3D` | `166, 107, 61` |
| Sweet | `#DB7093` | `219, 112, 147` |
| Sour | `#96B33D` | `150, 179, 61` |
| Salty | `#78A9C5` | `120, 169, 197` |

## License

Released under the MIT License; see [LICENSE](LICENSE). Third-party files under `references/` remain governed by their respective upstream licenses.
