# Evidence and artifact index

[Return to README](../README.md)

The six original executed notebooks and all original files under `results/` and `models/` are preserved byte-for-byte from the submitted source archive. The original README is preserved as [`original-readme.md`](original-readme.md). The final report and demonstration summarize those historical artifacts; new figures are derived from the saved CSVs rather than new training.

| Claim / experiment | Primary evidence |
|---|---|
| Data sizes, schemas, EDA, user activity | [Download](../notebooks/00_download_data.ipynb), [EDA](../notebooks/01_eda.ipynb) |
| Original neural baseline | [CI2 report](../check-in-2.md), [original full-catalog metrics](../results/checkin2_full_catalog_test_metrics.csv), [training history](../results/checkin2_training_history.csv), [configuration](../results/checkin2_config.json) |
| Revised baseline | [Notebook](../notebooks/02_neural_baseline_v2.ipynb), [v2 results](../results/checkin2_v2/) |
| Cap selection and uncertainty | [Notebook](../notebooks/03_cap_ablation.ipynb), [cap ablation results](../results/cap_ablation_v3/) |
| Hybrid architecture and validation | [Notebook](../notebooks/04_hybrid_recommender.ipynb), [config](../results/checkin3_hybrid/checkin3_config.json), [validation summary](../results/checkin3_hybrid/checkin3_validation_summary.csv), [training history](../results/checkin3_hybrid/hybrid_training_history.csv) |
| Primary final metrics | [Full-catalog comparison](../results/checkin3_hybrid/checkin3_full_catalog_test_metrics.csv), [paired effects](../results/checkin3_hybrid/checkin3_paired_full_catalog_differences.csv), [per-user results](../results/checkin3_hybrid/checkin3_per_user_full_catalog.csv) |
| Secondary sampled results | [Sampled comparison](../results/checkin3_hybrid/checkin3_sampled_test_metrics.csv) |
| Failure analysis | [Target-level hits](../results/checkin3_hybrid/checkin3_target_level_test_hits.csv), [item strata](../results/checkin3_hybrid/checkin3_item_sparsity_and_metadata.csv), [metadata coverage](../results/checkin3_hybrid/checkin3_metadata_coverage.csv) |
| Qualitative examples | [CI3 report](../check-in-3.md), [final demo](../notebooks/05_final_demo.ipynb), original hybrid notebook section 17 |

## Model checkpoints

| File | Purpose |
|---|---|
| `models/ncf_checkin2.pt` | Original five-epoch neural baseline |
| `models/ncf_checkin2_v2.pt` | Revised neural baseline |
| `models/ncf_cap_ablation_v3_1000.pt` | Cap-1,000 control |
| `models/ncf_cap_ablation_v3_2000.pt` | Cap-2,000 control reused in hybrid comparison |
| `models/hybrid_ncf_checkin3_cap2000.pt` | Final genre-aware model |

The new `src/checkpoint_demo.py` loads the last two weights for small inference probes. Historical results are immutable within the demo path. The full experiment notebooks regenerate their own artifacts when run, so preserve a submission copy before training. Checkpoints are PyTorch files; load only trusted project files.

`docs/original_artifacts.sha256` lists SHA-256 checksums for the original notebooks, model checkpoints, result CSV/JSON files, two check-in reports and archived README. From the repository root, verify with `shasum -a 256 -c docs/original_artifacts.sha256` (macOS) or `sha256sum -c docs/original_artifacts.sha256` (Linux).

Regenerate the four report figures with `python src/result_figures.py` after installing the demo dependencies. This reads saved CSVs and writes only `docs/figures/`.
