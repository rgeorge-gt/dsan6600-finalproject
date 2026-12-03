"""Score recorded held-out targets using saved project weights, without raw data.

This is not a full-catalog recommendation: ownership masks are not shipped.
The original top-10 hit flags are read from the saved evaluation, not recomputed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "models/ncf_cap_ablation_v3_2000.pt"
HYBRID = ROOT / "models/hybrid_ncf_checkin3_cap2000.pt"
TARGETS = ROOT / "results/checkin3_hybrid/checkin3_target_level_test_hits.csv"


def load_checkpoint(path: Path) -> dict:
    """Restricted loading for the project's NumPy app-ID metadata and tensors."""
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # NumPy 1.x
        from numpy.core.multiarray import _reconstruct
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"),
               _reconstruct, np.ndarray, np.dtype, type(np.dtype("int64"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def logits(state: dict, user: int, item_indices: np.ndarray) -> np.ndarray:
    """Exactly the saved model's evaluation-mode forward pass; dropout is off."""
    items = torch.as_tensor(item_indices, dtype=torch.long)
    u = state["user_embedding.weight"][user].expand(len(items), -1)
    i = state["item_embedding.weight"][items]
    if "genre_projection.weight" in state:
        i = i + F.linear(state["genre_features"][items], state["genre_projection.weight"])
    x = torch.cat((u, i), dim=1)
    for layer in (0, 3):
        x = F.relu(F.linear(x, state[f"mlp.{layer}.weight"], state[f"mlp.{layer}.bias"]))
    return F.linear(x, state["mlp.6.weight"], state["mlp.6.bias"]).squeeze(-1).numpy()


def score_targets(user: int = 592) -> pd.DataFrame:
    targets = pd.read_csv(TARGETS)
    subset = targets.loc[targets.user_idx == user].copy()
    if len(subset) != 5:
        raise ValueError("Choose an existing anonymous user index with five saved test targets (0–785).")
    base, hybrid = load_checkpoint(BASELINE), load_checkpoint(HYBRID)
    mapping = np.asarray(base["item_appids"])
    bs, hs = base["model_state_dict"], hybrid["model_state_dict"]
    if not np.array_equal(mapping, hybrid["item_appids"]):
        raise ValueError("Checkpoint item mapping mismatch")
    if not (base["seed"] == hybrid["seed"] == 42 and
            base["cap_per_user"] == hybrid["cap_per_user"] == 2000):
        raise ValueError("Checkpoint configuration mismatch")
    if (bs["user_embedding.weight"].shape != hs["user_embedding.weight"].shape or
        bs["item_embedding.weight"].shape != hs["item_embedding.weight"].shape or
        len(mapping) != hs["item_embedding.weight"].shape[0] or
        hs["genre_features"].shape != (len(mapping), 9)):
        raise ValueError("Checkpoint dimensions mismatch")
    items = subset.test_item_idx.to_numpy(dtype=np.int64)
    if not (0 <= user < bs["user_embedding.weight"].shape[0] and
            (items >= 0).all() and (items < len(mapping)).all()):
        raise ValueError("Saved user/item indices out of range")
    base_scores, hybrid_scores = logits(bs, user, items), logits(hs, user, items)
    if not (np.isfinite(base_scores).all() and np.isfinite(hybrid_scores).all()):
        raise ValueError("Non-finite checkpoint logits")
    return pd.DataFrame({
        "appid": mapping[items],
        "recognized_genre": subset.has_gameplay_genre.to_numpy(),
        "id_only_logit": base_scores,
        "hybrid_logit": hybrid_scores,
        "recorded_id_only_top10_hit": subset.baseline_hit.to_numpy(),
        "recorded_hybrid_top10_hit": subset.hybrid_hit.to_numpy(),
    }).sort_values("hybrid_logit", ascending=False, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", type=int, default=592, help="Anonymous historical user index (0–785).")
    args = parser.parse_args()
    try:
        table = score_targets(args.user)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Anonymous user {args.user}: checkpoint logits on five saved held-out targets")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nRecorded hits are historical full-catalog outcomes, not inferred from these five scores.")
    print("Logits are not calibrated probabilities; sorting five targets is not a full recommendation list.")


if __name__ == "__main__":
    main()
