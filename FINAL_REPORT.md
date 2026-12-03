# Final report — Learning player preferences with neural Steam recommendations

**DSAN 6600 | Deep Learning | Fall 2026**

[Repository overview](README.md) · [Reproduce](docs/REPRODUCIBILITY.md) · [Demo](notebooks/05_final_demo.ipynb)

## Abstract

This project investigates whether neural collaborative filtering (NCF) improves personalized Steam game rankings and whether a lightweight genre representation adds value beyond ID embeddings. We use 11.3 million user–game ownership records from 786 existing Steam accounts. Positive recorded lifetime playtime is the implicit engagement signal. The experiments progress from a popularity reference and a five-epoch NCF baseline to a revised training procedure, a nested training-cap ablation, and a genre-aware NCF model. In the primary full-catalog evaluation (approximately 35,477 eligible candidates per user), the hybrid attains Recall@10 of 0.3092 and NDCG@10 of 0.3197, versus 0.2929 and 0.3026 for its matched ID-only control. A paired user bootstrap gives a 95% interval of [0.00730, 0.02731] for the NDCG improvement. However, neither model recovers any of the 17 test targets with zero capped training-positive users. The evidence supports a modest average benefit from the hybrid under this specific experimental design, not a general solution to cold start or a demonstration of future engagement.

## 1. Motivation and scope

A large storefront makes game discovery difficult, and non-personalized popularity rankings can repeatedly expose the same titles. User–item embeddings offer a way to represent heterogeneous player preferences without requiring explicit ratings. A content pathway may help share information across games with similar gameplay genres. The research question is whether this approach improves top-10 ranking over popularity and, more importantly, over a well-trained ID-only neural control.

The initial proposal ([CI1](check-in-1.md)) included conventional matrix factorization and richer metadata such as developer and description. The completed work concentrates on neural models with a single genre extension to make the comparison interpretable. Conventional matrix factorization was not implemented, so results cannot establish that nonlinear neural interactions outperform conventional personalized factor models. The task is existing-user offline recommendation among observed app IDs, not new-user inference or production deployment.

## 2. Data and evaluation

### Data and preparation

The public [Steam dataset](https://huggingface.co/datasets/frankjc2022/steam-dataset) supplies `user_games` (11,285,290 rows, nine columns) and `games` (47,811 rows, 29 columns). The executed [EDA](notebooks/01_eda.ipynb) identifies 786 distinct users, 49,830 distinct app IDs and no duplicate user–game pairs. Ownership matrix density is 28.81%; 6,797,227 records (60.23%) have zero recorded playtime. Only 4,488,063 positive-playtime interactions enter the positive pool. Median ownership is 12,674 titles and median played games is 6,132. This is an unusually active cohort, not a representative random sample of Steam players.

Positive interactions are defined as `playtime_forever > 0`. Lifetime playtime reflects engagement, not satisfaction; a positive interaction could include a brief unsuccessful trial. The initial EDA considered stricter thresholds but the final experiments use the same binary definition. Game metadata is deduplicated by app ID for the modeling stages. We retain games with missing metadata rather than changing the evaluation universe.

### Split and candidate sets

All 786 users meet the minimum eligibility criterion of 15 positive games and at least one unowned game. Seed 42 defines random per-user holdouts, since the interaction table has no timestamps. Five distinct positives per user are held out for validation and five for test (3,930 each). The remaining 4,480,203 positive pairs form the uncapped training pool. User histories determine candidate eligibility before training subsampling: omitted positives, owned-but-unplayed games and held-out targets are never used as training negatives. Two unowned game IDs per positive are sampled afresh each epoch. Unowned does not mean disliked.

For evaluation, each user receives the five withheld positives for that split plus eligible unowned titles; all other owned games are masked. Model selection uses sampled validation NDCG@10 with 1,000 unowned negatives. The secondary sampled test uses 2,000 negatives; the primary test ranks every eligible unowned app ID in the observed universe, averaging 35,477.1 total candidates per user. Each comparison uses identical candidate sets within the experiment. The test is an artificial recovery task where targets are known played games temporarily treated as eligible, not a measurement of future discovery. The observed catalog is not the entire live Steam store.

### Metrics

For user u, let H be the set of five held-out positives and R the ordered top-10 recommendation list. Recall@10 = |H ∩ R| / 5. Hit Rate@10 is 1 if the intersection is nonempty, otherwise 0. NDCG@10 divides the sum of binary relevant-item gains discounted by log2(rank + 1) by the ideal discounted gain for five positives. All three metrics are averaged over users. Coverage@10 is the number of unique recommended app IDs across all users divided by 49,830. Coverage complements ranking accuracy but does not by itself establish recommendation diversity or fairness.

## 3. Check-in 2: neural baseline

The non-personalized popularity baseline counts distinct training-positive users per game, then filters ineligible items. The ID-only NCF learns a 32-dimensional embedding for each user and game. Concatenated vectors enter a 64 → 32 → 1 MLP with ReLU and dropout 0.10. The scalar output is a logit trained with binary cross-entropy (`BCEWithLogitsLoss`). Adam uses learning rate 0.001, weight decay 1e-6 and batches of 2,048. There are 1,625,985 trainable parameters. The original cap of 1,000 sampled positives per user yields 741,664 training-positive pairs (16.55% of the uncapped pool).

The [original CI2 report](check-in-2.md) and [notebook](notebooks/02_neural_baseline.ipynb) show that NCF improved full-catalog NDCG from 0.0763 to 0.1831. However, popularity was computed from capped training positives, weakening the non-neural reference; neural validation NDCG rose from 0.4686 to 0.5524 over five epochs, with the best epoch equal to the training limit. We could not conclude the model had converged. These observations motivate a stronger baseline rather than treating CI2's initial gains as the final result.

## 4. Baseline refinement and training-cap ablation

The [revised baseline](notebooks/02_neural_baseline_v2.ipynb) computes popularity from all 4,480,203 post-holdout positives and allows NCF up to 50 epochs, with patience five and checkpoint selection by highest sampled validation NDCG. It restores epoch 28 after stopping at epoch 33. The revised popularity and NCF reach NDCG 0.1454 and 0.2928 respectively. Both training duration and popularity reference changed relative to the original CI2 comparison; this is not an isolated architecture effect.

The [cap ablation](notebooks/03_cap_ablation.ipynb) preserves the exact revised split and cap-1,000 samples, extending them with additional independently shuffled training-only positives for the 2,000 condition. Both use the same architecture, seed and early-stopping rule. The uncapped popularity reference is unchanged.

| Training cap | Positive pairs | Share of pool | Items with positive training signal | Best val NDCG | Best epoch | Training seconds (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 | 741,664 | 16.55% | 34,485 | 0.6682 | 28 | 346.4 |
| 2,000 | 1,405,660 | 31.37% | 38,572 | 0.6905 | 18 | 424.1 |

![Sampled validation learning curves](docs/figures/learning_curves.png)

Cap 2,000 was selected **by validation**, before interpreting test results. Full-catalog Recall rises from 0.2827 to 0.2929 and NDCG from 0.2928 to 0.3026, but Hit Rate drops from 0.7379 to 0.7265. The paired bootstrap Recall difference is +0.01018 (95% CI approximately [0, 0.02087]) and NDCG is +0.00977 ([-0.00013, 0.01964]). Neither interval clearly excludes zero. The cap is a computational tradeoff: it covers more item IDs, but the gain varies across users and training still uses less than one-third of available positives. Lower-activity users within this highly active cohort see slightly worse Recall at cap 2,000 (0.2595 vs 0.2603). This does not demonstrate poor performance on genuinely low-history accounts.

Sources: [cap configuration](results/cap_ablation_v3/cap_ablation_config.json), [coverage](results/cap_ablation_v3/cap_ablation_data_coverage.csv), [validation summary](results/cap_ablation_v3/cap_ablation_validation_summary.csv), [paired effects](results/cap_ablation_v3/cap_ablation_paired_full_catalog_differences.csv), [activity strata](results/cap_ablation_v3/cap_ablation_full_catalog_activity_groups.csv).

## 5. Check-in 3: genre-aware hybrid extension

The [hybrid notebook](notebooks/04_hybrid_recommender.ipynb) uses nine gameplay genres: Action, Adventure, Casual, Simulation, RPG, Strategy, Sports, Racing and Massively Multiplayer. Indie, Early Access and Free To Play are excluded because they are not gameplay genres. A game's multi-hot genre vector is divided by the square root of its label count (with a minimum denominator of one). Of 49,830 observed IDs, 47,679 match metadata and 43,911 (88.1%) have a recognized genre. The remaining 5,919 retain an all-zero vector; no items are dropped.

```mermaid
flowchart LR
    U[User ID] --> UE[User embedding: 32]
    I[Game ID] --> IE[Game embedding: 32]
    G[Normalized multi-hot genres: 9] --> P[Linear projection: 9 to 32]
    IE --> A[Sum]
    P --> A
    UE --> C[Concatenate: 64]
    A --> C
    C --> M[MLP: 64 to 32 to 1]
    M --> S[Preference logit]
```

The ID-only architecture omits the genre projection and sum. The hybrid adds a bias-free linear transformation of the genre vector to the learned game embedding, leaving the MLP unchanged. The projection is initialized to zero; the notebook verifies equal initial predictions for both architectures. It adds 9 × 32 = 288 trainable parameters (total 1,626,273). Both models use the identical 1,405,660 training-positive pairs, deterministic negative-sampling schedule, optimizer settings and evaluation candidates. The control is loaded from the cap-2,000 checkpoint; its full-catalog Recall, NDCG and Hit Rate are checked against the prior experiment to six decimals. The hybrid is trained independently, selecting epoch 36 and stopping at 41 (703.8 s CPU). Validation NDCG improves from 0.6905 to 0.7010. The control was not retrained during this notebook, so no side-by-side runtime claim is made.

## 6. Final results and uncertainty

### Full-catalog performance across the project

| Experiment / model | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| CI2 original popularity | 0.0840 | 0.0763 | 0.3206 | 2.01% |
| CI2 original NCF | 0.1817 | 0.1831 | 0.5483 | 4.53% |
| Revised popularity (uncapped) | 0.1450 | 0.1454 | 0.4771 | 3.83% |
| Revised NCF / cap 1,000 | 0.2827 | 0.2928 | 0.7379 | 7.63% |
| ID-only NCF / cap 2,000 | 0.2929 | 0.3026 | 0.7265 | 7.92% |
| **Hybrid genre NCF / cap 2,000** | **0.3092** | **0.3197** | **0.7545** | **8.08%** |

![Final full-catalog comparison](docs/figures/final_comparison.png)

The original and revised baselines differ in training duration and popularity history. The last two rows form the controlled architectural comparison. Hybrid minus ID-only NDCG is +0.01715 (+5.67% relative); Recall is +0.01628 (+5.56% relative, 64 additional recovered targets of 3,930). Hit Rate increases by 2.80 percentage points. Coverage rises by only 0.16 percentage points. Better accuracy does not necessarily entail substantially broader catalog exposure.

The sampled test is easier: hybrid NDCG is 0.6124 and Recall is 0.6010 against 2,005 candidates. Its scores cannot be compared directly with full-catalog scores, and we prioritize the latter.

### Paired user-level effects

A 2,000-draw paired bootstrap resamples users with replacement and computes a mean hybrid-minus-control effect over the same test candidates.

| Metric | Mean change | 95% bootstrap interval | Improved / same / worsened users |
|---|---:|---:|---:|
| Recall@10 | +0.01628 | [0.00662, 0.02646] | 175 / 484 / 127 |
| NDCG@10 | +0.01715 | [0.00730, 0.02731] | 313 / 218 / 255 |
| Hit Rate@10 | +0.02799 | [0.00254, 0.05471] | 65 / 678 / 43 |

![Paired user effects](docs/figures/paired_effects.png)

All intervals exclude zero under this resampling procedure. This supports an average benefit for the fitted models and observed cohort, not a universal effect for independent training seeds or future users. Test outcomes are reused across iterations, so the intervals are descriptive and do not adjust for exploratory decisions or training variability. Individual harm matters: 255 users experience lower NDCG even when the overall average improves.

Evidence: [CI2 full test](results/checkin2_full_catalog_test_metrics.csv), [revised full test](results/checkin2_v2/checkin2_full_catalog_test_metrics.csv), [cap full test](results/cap_ablation_v3/cap_ablation_full_catalog_test_metrics.csv), [final full test](results/checkin3_hybrid/checkin3_full_catalog_test_metrics.csv), [sampled test](results/checkin3_hybrid/checkin3_sampled_test_metrics.csv), [paired effects](results/checkin3_hybrid/checkin3_paired_full_catalog_differences.csv), [per-user outcomes](results/checkin3_hybrid/checkin3_per_user_full_catalog.csv).

## 7. Failure analysis and qualitative examples

### Sparse targets and missing metadata

| Cap-2,000 training-positive users per target game | Held-out instances | ID-only target recall | Hybrid target recall |
|---|---:|---:|---:|
| 0 | 17 | 0.0000 | 0.0000 |
| 1–4 | 106 | 0.0000 | 0.0094 |
| 5–19 | 285 | 0.0386 | 0.0561 |
| 20+ | 3,522 | 0.3237 | 0.3401 |

![Sparse target recovery](docs/figures/sparse_targets.png)

The hybrid improves recovery for items with positive training support but the 1–4 group gains just one target. The 20+ group contains 89.6% of all held-out instances and accounts for 58 of the 64 additional hits. Neither model recovered any of the 17 zero-training-positive instances. These are games with no capped positive training signal, not necessarily completely unseen app IDs or items never sampled as negatives. True new-game and new-user cold start remain untested.

For the 3,732 held-out targets with recognized genres, recall increases from 0.2950 to 0.3100; for the 198 without recognized genres, it increases from 0.2525 to 0.2929. The improvement in the latter group does not imply their missing content was recovered: changes in scores for other candidate items can change the ranks of zero-vector items.

### What individual rankings reveal

The original hybrid notebook's full-catalog examples illustrate heterogeneous outcomes. Anonymous user 592 moves from one to four recovered targets: *The Incredible Adventures of Van Helsing: Final Cut* reaches rank 2, *The Marvellous Miss Take* rank 6, and *She Remembered Caterpillars* rank 8. The last game has no recognized genre. In contrast, user 101 falls from three to one recovered target; *Kill The Bad Guy* remains at rank 1, while *Love Breakout* and *BANZAI PECAN: The Last Hope For the Young Century* leave the top 10. These are selected illustrative cases, not representative draws. A non-hit is not proof that the player would dislike a recommendation. Full saved rankings and the separate checkpoint inference probe are in the [demo](notebooks/05_final_demo.ipynb).

Sources: [item strata](results/checkin3_hybrid/checkin3_item_sparsity_and_metadata.csv), [target-level hits](results/checkin3_hybrid/checkin3_target_level_test_hits.csv), [metadata audit](results/checkin3_hybrid/checkin3_metadata_coverage.csv), [CI3 report](check-in-3.md).

## 8. Limitations, reflection and next steps

| Limitation | Consequence | Next experiment |
|---|---|---|
| Small, unusually active user cohort | Generalization to casual or new users is unknown. | Sample a broader cohort and evaluate by history length, including cold-start users. |
| No interaction timestamps | Random holdouts may use information recorded after a held-out interaction. | Obtain timestamped events and use chronological train/validation/test splits. |
| Positive playtime is a noisy proxy; unowned items are weak negatives | Retrieval is not enjoyment, purchase likelihood or causal engagement lift. | Compare thresholds and confidence-weighted implicit objectives; evaluate with explicit feedback where available. |
| Single seed and repeated use of test results | User-bootstrap intervals omit training variability and exploratory selection effects. | Reserve a new test set and repeat independent training seeds with matched splits. |
| Limited genre coverage and broad labels | Metadata may be too coarse for nuanced tastes; zero-support items remain difficult. | Test a genre-pathway ablation, content-only model and item-disjoint split before expanding metadata. |
| No conventional matrix factorization baseline | NCF's incremental value over personalized factorization is unknown. | Compare implicit ALS or BPR with matched data and candidates. |
| Positive cap and evaluation restricted to observed IDs | Training omits most positive pairs; ranking does not span the live storefront. | Test cost–accuracy tradeoffs with larger caps and retrieval/reranking at realistic scale. |

The important lesson is that baseline quality and evaluation design matter as much as adding a neural feature. The revised popularity benchmark and validation-based early stopping prevent attributing weak-reference effects to architecture. The cap ablation demonstrates why higher average scores alone are not enough to justify a modeling choice; the genre experiment provides stronger paired evidence but still has clear failure slices. A practical recommendation system would need independent temporal evaluation and tests on new users and games before deployment. No online A/B test, explicit preference study, or downstream business impact was measured.

## 9. Conclusion and reproduction status

The completed project supports the original research question against a non-personalized popularity benchmark. It also supports the more focused extension question: adding a small genre projection to a matched ID-only NCF produces a positive average NDCG difference on this cohort. The effect is modest, heterogeneous and concentrated among games with positive training history. A conventional factorization comparison and evidence of true cold-start generalization remain outstanding.

The repository includes original executed notebooks, all five checkpoints and the CSV/JSON evidence used in this report. The new data-free demo replays the evidence and performs a restricted inference probe using real saved weights; it does not rerun the historical training or full-catalog evaluation. Raw data and exact dependency versions were not included in the original archive, and no immutable upstream dataset revision was recorded. See [reproducibility](docs/REPRODUCIBILITY.md) and [artifact index](docs/ARTIFACTS.md) for the paths needed to verify these findings.
