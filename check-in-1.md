# Check-in 1 — Problem definition and exploratory analysis

**DSAN 6600 · Steam Game Recommender**

## Research question

Can learned neural user–game representations improve top-N recommendations over simple baselines? Steam's large catalog motivates personalized discovery. Ownership and lifetime playtime provide a useful behavioral signal, but neither indicates whether a player enjoyed a game. The initial plan was to evaluate a popularity baseline, conventional matrix factorization and neural collaborative filtering, followed by a metadata-aware neural extension. The completed project implements popularity, ID-only NCF and genre-aware NCF; conventional matrix factorization remains future work.

## Data audit

The [download notebook](notebooks/00_download_data.ipynb) retrieves `user_games` and `games` from Hugging Face. The [executed EDA](notebooks/01_eda.ipynb) uses DuckDB to query local Parquet files rather than loading every column into memory. Recorded findings:

| Quantity | Value |
|---|---:|
| Interaction rows | 11,285,290 |
| Unique users | 786 |
| Observed app IDs | 49,830 |
| Metadata rows | 47,811 |
| Ownership matrix density | 28.81% |
| Ownership matrix sparsity | 71.19% |
| Positive-playtime rows | 4,488,063 |
| Zero-playtime rows | 6,797,227 |
| Median games owned per user | 12,674 |
| Median games played per user | 6,132 |
| Duplicate user–game pairs | 0 |

The threshold audit found 4,131,055 interactions at 30+ minutes, 3,920,240 at 60+ minutes and 3,301,702 at 120+ minutes. We retained positive recorded playtime as the primary signal to exclude unused ownership without discarding short play sessions. A threshold-sensitivity model experiment was not completed. The metadata audit identified genres as a plausible extension; later modeling uses deduplicated app IDs and reports exact metadata coverage. The EDA's initial metadata join count (49,880) is inflated by duplicate metadata rows; see CI3 for the deduplicated 49,830-ID universe.

## Consequences for model design

The sample contains many interactions but only 786 unusually active users. Even the median library is far larger than a typical casual user's, limiting generalization. The long tail creates uneven item training support. The final design therefore evaluates catalog coverage and sparse-game recovery in addition to average ranking metrics. No interaction timestamp is available, so random per-user holdouts replace chronological forecasting. Unowned games are sampled as negatives; owned-but-unplayed games are masked rather than labeled dislikes.

## Transition to CI2

The initial evaluation plan became five validation and five test positives per eligible user, Recall@10 and NDCG@10 as primary ranking metrics, with Hit Rate@10 and catalog coverage as complementary measures. A per-user positive cap controls training cost and limits domination by very large libraries. The final cap was examined experimentally rather than assumed optimal.

[Original project README (historical planning notes)](docs/original-readme.md) · [CI2 report](check-in-2.md) · [Final report](FINAL_REPORT.md)
