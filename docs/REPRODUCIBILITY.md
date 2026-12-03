# Reproducibility and run guide

[Return to README](../README.md)

## 1. Choose a path

| Goal | Required artifacts | Steps |
|---|---|---|
| Review evidence | Included | Open `docs/final_demo.html` locally or inspect `notebooks/05_final_demo.ipynb` on GitHub. |
| Run small demo | Included checkpoints and CSVs | Install `requirements-demo.txt`, run `python src/checkpoint_demo.py --user 592`, or execute the demo notebook. No download or retraining. |
| Reproduce final experiment | Original raw data + included control checkpoint | Run download, then hybrid notebook. This trains the hybrid and scores all models. |
| Reproduce complete history | Original raw data | Run notebooks 00, 01, 02, 02 v2, 03, 04 in sequence. |

## 2. Environment

The original notebooks record Python 3.12.2 in a local Anaconda Jupyter environment; all saved experiment configurations report CPU. Notebooks select CUDA, MPS or CPU automatically when available. For comparison with the historical CPU run, replace the device-selection block in a **working copy** with `DEVICE = torch.device('cpu')` before executing. Different hardware and library releases may change results even with seed 42. Exact original dependency versions were not recorded; the requirements specify compatible dependency ranges for the new demo and the original package names for full experiments, not a historical lockfile.

From the repository root (macOS/Linux):

```bash
python3 --version  # use Python 3.12
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name steam-recommender --display-name "Python (Steam Recommender)"
jupyter notebook
```

Alternatively use a Python 3.12 Conda environment and the same pip install/kernel commands. In Jupyter or VS Code, select **Python (Steam Recommender)** rather than the original machine-specific `anaconda-base` kernel. Start in the repository root or the `notebooks/` folder; original path logic supports both. Allow several GB for Parquet files, download caches and intermediate memory; exact peak RAM was not recorded.

## 3. Obtain data

Run every cell in `00_download_data.ipynb`. The notebook downloads both configurations and saves the files under `data/raw/` (see [data instructions](../data/README.md)). The notebook's `%pip install ipykernel` line is redundant after environment setup; it can be skipped if the kernel is already installed. Check the recorded dimensions: 11,285,290 interaction rows, 47,811 metadata rows and 49,830 observed app IDs. Existing local files are skipped by the download helper; its manifest may then record only their paths/status. To avoid stale cache or changed upstream data, retain the original snapshot where available. No immutable dataset revision was recorded.

## 4. Full experiment sequence

Execute from top to bottom with a fresh kernel per notebook. Keep `RUN_FULL_CATALOG_TEST=True` in the model notebooks. No separate training CLI existed in the original project: training, evaluation and result export are explicit notebook sections. Do not run partial cells out of order unless debugging. Run in a separate copy: notebooks overwrite their corresponding saved outputs, and 04 checks prior control results for agreement.

| Notebook | What it executes | Outputs |
|---|---|---|
| `00_download_data.ipynb` | Download data and manifest | `data/raw/` |
| `01_eda.ipynb` | Audit schemas, activity, playtime, sparsity and metadata | Saved notebook tables and charts |
| `02_neural_baseline.ipynb` | Original capped popularity + five-epoch ID-only neural training; sampled and full test | `results/checkin2_*`, `models/ncf_checkin2.pt` |
| `02_neural_baseline_v2.ipynb` | Uncapped popularity; cap-1,000 neural with validation early stopping | `results/checkin2_v2/`, `models/ncf_checkin2_v2.pt` |
| `03_cap_ablation.ipynb` | Nested cap 1,000/2,000 training, paired test comparisons | `results/cap_ablation_v3/`, `models/ncf_cap_ablation_v3_*.pt` |
| `04_hybrid_recommender.ipynb` | Rebuild split and metadata; reuse cap-2,000 control (or train if absent); train hybrid; evaluate and export | `results/checkin3_hybrid/`, `models/hybrid_ncf_checkin3_cap2000.pt` |
| `05_final_demo.ipynb` | Read saved results, display examples and score held-out targets with checkpoints | Notebook display only |

For the shortest **full** final experiment, skip 01–03 and run 04 after acquiring data, using the included cap-2,000 checkpoint. The checkpoint is tied to the recorded sorted app-ID mapping and original user ordering. The notebook asserts the cap, seed, item mapping and training-pair count; it checks that full-catalog control metrics agree with the previous cap-ablation output. These checks are useful but not a cryptographic guarantee of an identical input dataset. If the control-reproduction assertion fails, investigate data, library or device differences; do not silently disable it to claim reproduction. The hybrid is always retrained by 04. It will write a new checkpoint and results. Historical cap-ablation training took 346 s (cap 1,000) and 424 s (cap 2,000); hybrid training took 704 s, excluding full-catalog scoring. These are recorded CPU timings, not promises for another machine.

### Optional command-line notebook execution

From the repo root, in a disposable copy:

```bash
mkdir -p reruns
jupyter nbconvert --to notebook --execute notebooks/04_hybrid_recommender.ipynb \
  --ExecutePreprocessor.kernel_name=steam-recommender \
  --ExecutePreprocessor.timeout=-1 --output-dir=reruns
```

Acquire data first. The command stores the executed notebook in `reruns/` but the notebook itself still writes model/result files to their usual project paths. The other notebooks can be executed the same way by changing the input filename. Original model notebooks use `torch.load(..., weights_only=False)` for their own prior checkpoint; only load trusted project-generated checkpoint files.

## 5. Lightweight checkpoint demo

```bash
python -m pip install -r requirements-demo.txt
python src/checkpoint_demo.py --user 592
python src/checkpoint_demo.py --user 101
```

The script loads the included cap-2,000 ID-only and hybrid checkpoints on CPU using a scoped, restricted PyTorch loader for NumPy mapping metadata. It scores five **recorded held-out target IDs** for an anonymous user index from the saved target-level CSV. The hybrid's genre matrix is already in its checkpoint buffer. The script verifies matching app-ID mappings and dimensions and reports logits (not calibrated probabilities). It also displays actual full-catalog hit flags from the historical CSV; these are recorded outcomes, not newly recomputed top-10 hits. The five-target ranking is a small inference probe, not a full-catalog recommendation, because the ownership masks are not included. The script does not accept new Steam IDs or unseen users.

Open `notebooks/05_final_demo.ipynb` and Run All for aggregate plots, paired differences, sparse-item diagnostics, real saved top-10 examples and checkpoint inference. An executed HTML rendering is included for reviewers. The new demo was executed using the packaged results/weights without raw data; the historical full training and evaluation were not rerun during packaging.
