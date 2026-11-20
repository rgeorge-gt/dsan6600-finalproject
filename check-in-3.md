# Check-in 3 — Hybrid Neural Collaborative Filtering with Steam Gameplay Genres

**Course:** DSAN 6600 — Deep Learning  
**Status:** Completed advanced extension; results from the executed `notebooks/04_hybrid_recommender.ipynb`.  
**Supporting notebooks:** [`02_neural_baseline.ipynb`](notebooks/02_neural_baseline.ipynb) (original Check-in 2), [`02_neural_baseline_v2.ipynb`](notebooks/02_neural_baseline_v2.ipynb) (corrected/longer-trained baseline), [`03_cap_ablation.ipynb`](notebooks/03_cap_ablation.ipynb) (cap sensitivity), and [`04_hybrid_recommender.ipynb`](notebooks/04_hybrid_recommender.ipynb) (advanced extension).

## 1. Research question and motivation

**Does incorporating learned gameplay-genre information improve personalized full-catalog Steam game recommendations beyond an appropriately trained, ID-only Neural Collaborative Filtering (NCF) baseline?** We also test whether the added metadata helps recover played games with few training interactions.

Check-in 2 established that an NCF model could outperform popularity ranking, but the initial five-epoch model had not converged. Subsequent work addressed the instructor's feedback by training with early stopping, computing popularity from all available *training* positives, and comparing 1,000 versus 2,000 positive examples per user. The cap-2,000 NCF became our stronger control for Check-in 3. The new focused extension is **genre-enhanced NCF**; it is not a prompt-engineering or agentic system.

## 2. Advanced extension: learned genre representation

The ID-only NCF model represents a user and a game using 32-dimensional learned ID embeddings, concatenates them, and passes the result through a two-hidden-layer MLP (64 → 32 → 1) to predict an implicit-positive interaction score.

The hybrid retains that architecture but changes the game's embedding input:

$$
\mathbf{v}_{i}^{\mathrm{hybrid}} = \mathbf{v}_{i}^{\mathrm{ID}} + W_{\mathrm{genre}}\mathbf{g}_{i}
$$

Here, `g_i` is a nine-element, square-root-normalized multi-hot vector of gameplay genres, and `W_genre` is a **trainable, bias-free 32 × 9 projection**, initialized to zero. The original user embedding and MLP are unchanged. The zero initialization makes initial hybrid predictions identical to the ID-only model, as verified by an assertion in the notebook; later training learns whether genre information helps the rankings. The extension adds **288 trainable parameters** (1,625,985 → 1,626,273), not an entirely new large architecture.

**Gameplay genres used:** Action, Adventure, Casual, Simulation, RPG, Strategy, Sports, Racing, Massively Multiplayer. The implementation deliberately excludes labels such as `Indie`, `Early Access`, and `Free To Play`, which are not gameplay genres.

### Metadata coverage

From 49,830 game IDs observed in user interactions, **47,679** match a row in `games.parquet`, and **43,911 (88.1%)** have at least one recognized gameplay genre. The remaining **5,919** are assigned an all-zero genre vector **without being removed from training or evaluation**. Of those, 2,151 lack a matching metadata row entirely. In the source metadata, 29,414 `Indie` labels were excluded from this feature representation.

## 3. Controlled comparison and evaluation protocol

Both neural models are compared on the **same 786 existing users**, under the same random per-user held-out split: five positive-playtime (`playtime_forever > 0`) interactions for validation and five for test, with `SEED = 42`. Game ownership information is retained so that owned-but-unplayed titles and excluded training positives are not mislabeled as negative preferences.

| Setting | ID-only NCF control | Hybrid genre NCF |
|---|---|---|
| Positive training cap | 2,000/user | **Same 2,000/user** |
| Positive training pairs | 1,405,660 | **Same 1,405,660** |
| Negative samples | 2 unowned games per positive; resampled per epoch | Same deterministic negative-sampling schedule |
| Embedding / MLP | 32-dimensional IDs; 64 → 32 → 1 | Same, plus genre projection |
| Optimization | Adam, LR 0.001, weight decay 1e-6, BCE-with-logits, dropout 0.1, batch 2,048 | Same |
| Checkpoint selection | Highest sampled-validation NDCG@10; max 50 epochs, patience 5 | Same |
| Test candidates | Five held-out positives + all other eligible *observed, unowned* game IDs | **Identical candidates** |

The ID-only control was loaded from `models/ncf_cap_ablation_v3_2000.pt` (the previously trained cap-ablation experiment). Its validation NDCG@10 was recomputed, and the notebook checked that its full-catalog Recall@10, NDCG@10, and Hit Rate@10 matched the prior cap-ablation output to six decimals. The hybrid was trained afresh. The uncapped popularity baseline uses all **4,480,203 post-holdout training-positive pairs**, not the neural-training sample.

The **primary** evaluation ranks approximately **35,477 eligible games per user on average** and reports Recall@10, NDCG@10, Hit Rate@10, and recommendation catalog coverage. A smaller candidate test (five positives plus 2,000 randomly sampled unowned games) is retained as a **secondary** diagnostic; results from these protocols should not be conflated. Both models are selected on validation—not test—performance.

## 4. Training and validation results

| Quantity | ID-only NCF, cap 2,000 | Hybrid NCF, cap 2,000 |
|---|---:|---:|
| Best sampled-validation NDCG@10 | 0.6905 | **0.7010** |
| Validation Recall@10 at selected checkpoint | 0.6774 | **0.6878** |
| Selected epoch | 18 | 36 |
| Total epochs trained in this notebook | Previously trained and checkpoint reused | **41 (early stopped)** |
| Trainable parameters | 1,625,985 | 1,626,273 |

The hybrid reached its best validation checkpoint at epoch 36 and stopped at epoch 41 after five epochs without improvement. The notebook restored the best model weights before evaluation and saved `models/hybrid_ncf_checkin3_cap2000.pt` locally. Recorded hybrid training time was **703.8 seconds** on CPU, excluding subsequent full-catalog scoring. We do not claim a measured side-by-side training-time comparison in this notebook because the control was loaded rather than retrained.

## 5. Primary results: full-catalog ranking

**All values below were produced by the completed Check-in 3 run.** Evaluation covered 786 users, 3,930 held-out positive game instances, and a mean of 35,477.1 candidates per user.

| Model | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| Popularity, **uncapped** training history | 0.1450 | 0.1454 | 0.4771 | 3.83% |
| ID-only NCF, cap 2,000 | 0.2929 | 0.3026 | 0.7265 | 7.92% |
| **Hybrid genre NCF, cap 2,000** | **0.3092** | **0.3197** | **0.7545** | **8.08%** |

Relative to the controlled ID-only model, hybrid NCF increased **Recall@10 by 0.0163 (approximately +5.6% relative)** and **NDCG@10 by 0.0172 (approximately +5.7% relative)**. Hit Rate@10 increased by approximately 2.80 percentage points. The observed catalog coverage improvement was smaller: **7.92% → 8.08%**. With five test positives per user, the Recall@10 difference represents approximately **64 additional retrieved held-out positives** across the cohort.

**Secondary sampled-candidate test** (2,005 candidates/user):

| Model | Recall@10 | NDCG@10 | Hit Rate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.3952 | 0.3945 | 0.8473 | 7.63% |
| ID-only NCF, cap 2,000 | 0.5847 | 0.5970 | 0.9644 | 10.70% |
| Hybrid genre NCF, cap 2,000 | **0.6010** | **0.6124** | **0.9720** | **10.79%** |

Sampled-candidate scores are considerably more optimistic and are not used as the primary claim.

## 6. Paired uncertainty: did users benefit consistently?

The notebook resampled users (2,000 paired bootstrap draws) to obtain **95% confidence intervals for the hybrid-minus-ID-only average**. Differences use each user's outcomes under identical held-out games and candidate lists.

| Metric | Mean difference | Paired bootstrap 95% CI | Users improved / unchanged / worsened |
|---|---:|---:|---:|
| Recall@10 | **+0.01628** | **[+0.00662, +0.02646]** | 175 / 484 / 127 |
| NDCG@10 | **+0.01715** | **[+0.00730, +0.02731]** | 313 / 218 / 255 |
| Hit Rate@10 | **+0.02799** | **[+0.00254, +0.05471]** | 65 / 678 / 43 |

All three intervals exclude zero, indicating a positive average difference for this trained-model comparison and user cohort under the bootstrap procedure. That is stronger evidence than the earlier 1,000-versus-2,000 training-cap experiment, where improvements were small and confidence intervals reached or crossed zero. **The bootstrap does not capture training-seed variation or correct for repeated model selection using test outcomes**; independent reruns would be needed for stronger generalization claims. Some users performed worse even though the average improved.

## 7. Item sparsity and missing-metadata analysis

**Recovery of held-out positive games by the number of cap-2,000 training users per game:**

| Training-positive users for an item | Held-out positive instances | ID-only recall | Hybrid recall |
|---|---:|---:|---:|
| 0 | 17 | 0.0000 | 0.0000 |
| 1–4 | 106 | 0.0000 | **0.0094** |
| 5–19 | 285 | 0.0386 | **0.0561** |
| 20+ | 3,522 | 0.3237 | **0.3401** |

Hybrid recall improved in every group with at least one training positive, but both models failed on the 17 test instances whose games had **zero** capped training-positive users. For the 1–4 group, 0.0094 recall means only **one recovered target** out of 106; this should not be treated as proof that the hybrid solves cold start. Most held-out positives (3,522/3,930) belong to the 20+ group, so aggregate improvements largely reflect performance on more frequently observed games.

**Recovery by recognized gameplay-genre coverage:**

| Target game has a recognized gameplay genre | Held-out positive instances | ID-only recall | Hybrid recall |
|---|---:|---:|---:|
| Yes | 3,732 | 0.2950 | **0.3100** |
| No | 198 | 0.2525 | **0.2929** |

Improvement among metadata-free targets does **not** mean that the model recovered their missing genre information. Genre-conditioned score changes for other candidate games can move metadata-free items up or down the ranking. This is a ranking-level observation, not proof of a causal metadata mechanism.

## 8. Full-catalog qualitative examples

These examples use anonymized **within-notebook user indices**, not Steam IDs, and the *hit* designation means a held-out played game appeared among the ten highest-ranked recommendations.

- **Improved — user 592:** ID-only NCF recovered **1/5**, whereas the hybrid recovered **4/5**. Besides *ABC Coloring Town*, the hybrid placed *The Incredible Adventures of Van Helsing: Final Cut* at rank 2, *The Marvellous Miss Take* at rank 6, and *She Remembered Caterpillars* at rank 8. Notably, the last title had no recognized gameplay-genre label; its inclusion does not demonstrate that metadata exists for it.
- **Worsened — user 101:** ID-only NCF recovered **3/5**, whereas the hybrid recovered **1/5**. *Kill The Bad Guy* remained a hit, but *Love Breakout* and *BANZAI PECAN: The Last Hope For the Young Century* dropped outside the top 10. Thus, the extension does not uniformly improve rankings.

## 9. Interpretation and remaining limitations

The focused genre extension improved **average full-catalog ranking accuracy** and modestly increased catalog coverage compared with a strong, converged cap-2,000 ID-only NCF control. The learned content pathway is a plausible mechanism for sharing information among games with similar broad genres, but this experiment alone does not isolate that mechanism from effects of model optimization and the additional parameters. A within-trained-hybrid genre-pathway ablation or multi-seed experiment would offer additional evidence.

The scope remains constrained by the data. The cohort consists of only **786 unusually active users**; results cannot be assumed to generalize to typical or new Steam accounts. Lacking interaction timestamps, the split tests historical held-out games, not future preference changes. Positive playtime is an **implicit engagement proxy**, not a rating of enjoyment. The evaluated universe consists of **observed app IDs**, not every game listed on Steam. Genre labels are broad, and 5,919 observed games lack usable gameplay-genre features. The results do not establish zero-interaction cold-start performance, which remained 0/17 in this test slice.

**Conclusion:** Check-in 3 demonstrates a successful, focused advanced neural extension under the prescribed controlled comparison. The hybrid has a positive measured average effect, while the sparse-item and user-level analyses show exactly where the result is limited.

## 10. Reproducibility, saved outputs, and submission

All output filenames below are generated by `notebooks/04_hybrid_recommender.ipynb` under `results/checkin3_hybrid/`:

| File | Contents |
|---|---|
| `checkin3_full_catalog_test_metrics.csv` | Primary three-model comparison |
| `checkin3_sampled_test_metrics.csv` | Secondary 2,005-candidate comparison |
| `checkin3_paired_full_catalog_differences.csv` | User-paired bootstrap estimates and intervals |
| `checkin3_item_sparsity_and_metadata.csv` | Sparse-item and metadata slices |
| `checkin3_metadata_coverage.csv` | Genre-coverage audit |
| `checkin3_validation_summary.csv` | Checkpoint selection and validation metrics |
| `hybrid_training_history.csv` | Hybrid epoch-by-epoch training history |
| `checkin3_per_user_full_catalog.csv` | Anonymized per-user metrics |
| `checkin3_target_level_test_hits.csv` | Held-out target-level recovery flags |
| `checkin3_config.json` | Experiment settings and limitations |

The trained hybrid weights are written to `models/hybrid_ncf_checkin3_cap2000.pt` locally. Large raw `.parquet` data files and `.pt` checkpoints are **not** intended for Git. To reproduce this run, obtain the dataset with `notebooks/00_download_data.ipynb`, generate the baseline with `notebooks/03_cap_ablation.ipynb` (unless its checkpoint exists locally), then run `notebooks/04_hybrid_recommender.ipynb` from the repository or notebooks directory. The notebook can retrain the control if the local v3 checkpoint is missing.

**Check-in 3 submission:** updated Git repository, this report, executed hybrid notebook/results, and an approximately **five-minute asynchronous progress video**. The video is a separate submission deliverable and is not produced by the notebook.

## Suggested five-minute video structure

| Time | Focus |
|---|---|
| 0:00–0:40 | Restate Check-in 2's ID-only NCF and why genre metadata is worth testing |
| 0:40–1:45 | Show the genre-vector construction and learned 32 × 9 projection; mention zero-initialized pathway and coverage |
| 1:45–3:00 | Explain the cap-2,000 controlled comparison and show the full-catalog metrics |
| 3:00–4:20 | Discuss paired confidence intervals, sparse-item results, and one success/failure example |
| 4:20–5:00 | Explain limitations and next steps without overclaiming cold-start performance |
