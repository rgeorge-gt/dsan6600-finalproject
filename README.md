# Steam Game Recommender

**DSAN 6600 · Deep Learning · Final project (Fall 2026)**

Can neural collaborative filtering learn useful preferences from Steam player histories, and does adding game genres improve personalized recommendations beyond a strong ID-only model?
This project ranks games for existing users using implicit feedback (positive lifetime playtime). The final model combines learned user and game embeddings with a small genre-feature projection. Its evaluation is an offline recovery task, not a prediction of future purchases or a deployed recommendation service.

## Key finding

On the same 786 existing users and approximately 35,477 eligible candidates per user, the genre-aware model achieved **0.3197 NDCG@10**, a **5.67% relative improvement** over its matched ID-only control. The paired user-bootstrap interval for the absolute NDCG difference is **[0.00730, 0.02731]**. The extension improves average ranking but does not reliably recover games with little or no training history.

| Final full-catalog test | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| Popularity (uncapped) | 0.1450 | 0.1454 | 0.4771 | 3.83% |
| ID-only NCF (cap 2,000) | 0.2929 | 0.3026 | 0.7265 | 7.92% |
| **Hybrid genre NCF (cap 2,000)** | **0.3092** | **0.3197** | **0.7545** | **8.08%** |

![Full-catalog ranking comparison](docs/figures/final_comparison.png)

Source: [final metrics](results/checkin3_hybrid/checkin3_full_catalog_test_metrics.csv) and [paired differences](results/checkin3_hybrid/checkin3_paired_full_catalog_differences.csv). Coverage is the share of 49,830 observed app IDs recommended at least once. The main result compares models trained with the same positive cap; the popularity benchmark is contextual.

## Start here

| Stage | Read | Executed notebook / evidence |
|---|---|---|
| Final report | [Final technical report](FINAL_REPORT.md) | [Final demo notebook](notebooks/05_final_demo.ipynb) · [Rendered demo (HTML)](docs/final_demo.html) |
| CI1: problem and data | [Check-in 1](check-in-1.md) | [Download](notebooks/00_download_data.ipynb) · [EDA](notebooks/01_eda.ipynb) |
| CI2: neural baseline | [Check-in 2](check-in-2.md) | [Original baseline](notebooks/02_neural_baseline.ipynb) · [Original results](results/checkin2_full_catalog_test_metrics.csv) |
| Baseline refinement | [Final report: baseline refinement](FINAL_REPORT.md#4-baseline-refinement-and-training-cap-ablation) | [Revised baseline](notebooks/02_neural_baseline_v2.ipynb) · [Cap ablation](notebooks/03_cap_ablation.ipynb) |
| CI3: advanced extension | [Check-in 3](check-in-3.md) | [Hybrid recommender](notebooks/04_hybrid_recommender.ipynb) · [Final results](results/checkin3_hybrid/) |
| Reproduction | [Run guide](docs/REPRODUCIBILITY.md) | [Artifact index](docs/ARTIFACTS.md) · [Data instructions](data/README.md) |

## Run the small demo (no raw data or retraining)

The saved results, trained checkpoints and genre-feature buffer are included. For a zero-install review, download and open `docs/final_demo.html` locally (GitHub may show HTML as source), or view the executed notebook on GitHub.
To run locally from the repository root using Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
python src/checkpoint_demo.py --user 592
```

This performs real CPU inference on the five recorded held-out targets for an anonymous existing user using both saved neural checkpoints. It does **not** recreate the user's full eligible candidate pool, which requires the original interaction data. Scores are logits, not calibrated probabilities. For the full results demo, including rankings saved from the original evaluation:

```bash
python -m ipykernel install --user --name steam-recommender --display-name "Python (Steam Recommender)"
jupyter notebook notebooks/05_final_demo.ipynb
```

Select the installed kernel, then Run All. The demo reads the existing CSVs and checkpoints without changing original results. See the [run guide](docs/REPRODUCIBILITY.md) for training/evaluation instructions.

## Reproduce training and evaluation

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Select the project Python kernel. Run `00_download_data.ipynb` to obtain the two Parquet files from [frankjc2022/steam-dataset](https://huggingface.co/datasets/frankjc2022/steam-dataset), then follow the notebook order in the [run guide](docs/REPRODUCIBILITY.md). To reproduce just the final comparison, run the download notebook and `04_hybrid_recommender.ipynb` with the included cap-2,000 control checkpoint and original data snapshot. The latter trains the hybrid and evaluates both models; it is not inference-only. Full runs write results and model files, so use a separate working copy to preserve the submitted evidence.

## Method at a glance

- **Data:** 11,285,290 ownership records, 786 users and 49,830 observed game IDs. Positive signal: `playtime_forever > 0`; zero-playtime ownership is not treated as a dislike.
- **Evaluation:** random per-user split (seed 42), five validation positives and five test positives. Both neural models rank identical eligible candidates; all other owned games are masked. Models are selected using sampled validation NDCG@10.
- **Model:** 32-dimensional user/game embeddings, a 64 → 32 → 1 MLP, and (hybrid only) a zero-initialized linear projection of nine gameplay genres added to the game embedding. The hybrid adds only 288 trainable parameters.

## What did not work or remains unproven

The initial five-epoch baseline was still improving when training ended. Extending training and correcting the popularity reference produced a stronger comparison. Doubling the training cap improved NDCG on average but did not produce a clear paired 95% interval above zero. In the final experiment, neither neural model retrieved any of the 17 targets with zero capped training-positive users. The cohort has unusually large libraries, the split is non-temporal and all experiments use one seed. The originally proposed matrix-factorization baseline was not implemented; superiority over conventional personalized factorization is untested.

## Repository layout

```text
README.md                  Project overview and entry point
FINAL_REPORT.md            Consolidated technical narrative
check-in-1.md              Data audit and initial design
check-in-2.md              Original neural baseline report
check-in-3.md              Advanced hybrid report
notebooks/                 Original executed experiments + final demo
results/                   Original CSV/JSON evidence
models/                    Five original PyTorch checkpoints
src/checkpoint_demo.py     Small data-free checkpoint scoring demo
docs/                      Run guide, artifact index, figures, rendered demo
data/README.md             Data acquisition and storage notes
requirements*.txt          Full and demo dependencies
```

Raw data and environments are excluded. All original experimental notebooks, result files and trained checkpoints are retained; the [original README](docs/original-readme.md) is preserved for historical context.