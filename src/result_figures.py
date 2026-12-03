"""Create report figures from the original saved evaluation CSVs (no training)."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/checkin3_hybrid'


def comparison():
    df = pd.read_csv(RESULTS / 'checkin3_full_catalog_test_metrics.csv')
    fig, ax = plt.subplots(figsize=(9, 4.6), layout='constrained')
    x = np.arange(3)
    for offset, col, label, color in [(-.23, 'recall@10', 'Recall@10', '#42779D'), (0, 'ndcg@10', 'NDCG@10', '#087F8C'), (.23, 'hitrate@10', 'Hit Rate@10', '#C18A46')]:
        bars = ax.bar(x + offset, df[col], width=.21, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
    ax.set_xticks(x, ['Popularity\n(uncapped)', 'ID-only NCF\n(cap 2,000)', 'Hybrid genre NCF\n(cap 2,000)'])
    ax.set_ylim(0, .87); ax.set_ylabel('Score'); ax.set_title('Full-catalog test: hybrid improves average ranking')
    ax.legend(loc='upper left', frameon=False, ncols=3); ax.spines[['top','right']].set_visible(False)
    return fig


def paired():
    df = pd.read_csv(RESULTS / 'checkin3_paired_full_catalog_differences.csv')
    fig, ax = plt.subplots(figsize=(8, 3.2), layout='constrained')
    y = np.arange(len(df)); m = df.mean_difference.to_numpy()
    ax.errorbar(m, y, xerr=[m-df.bootstrap_95ci_lower,df.bootstrap_95ci_upper-m], fmt='o', color='#087F8C', capsize=5, lw=2)
    ax.axvline(0, color='#727272', ls='--'); ax.set_yticks(y, ['Recall@10','NDCG@10','Hit Rate@10']); ax.invert_yaxis()
    ax.set_xlabel('Hybrid minus ID-only (absolute score)'); ax.set_title('Paired user-bootstrap effects (95% intervals)')
    ax.spines[['top','right']].set_visible(False); return fig


def sparse():
    df = pd.read_csv(RESULTS / 'checkin3_item_sparsity_and_metadata.csv')
    df = df[df.slice_type=='item_train_frequency'].set_index('slice').loc[['0','1-4','5-19','20+']]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    x=np.arange(len(df)); ax.bar(x-.18, df['baseline_target_recall@10'], .35, label='ID-only NCF', color='#42779D'); ax.bar(x+.18, df['hybrid_target_recall@10'], .35, label='Hybrid NCF', color='#087F8C')
    ax.set_xticks(x, [f'{s}\n(n={n:,})' for s,n in zip(df.index,df.n_test_positives)])
    ax.set_xlabel('Training-positive users per held-out game'); ax.set_ylabel('Target recovery rate'); ax.set_ylim(0,.39)
    ax.set_title('Both models struggle with sparse targets'); ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False); return fig


def learning():
    cap=pd.read_csv(ROOT/'results/cap_ablation_v3/cap_ablation_training_history.csv')
    h=pd.read_csv(RESULTS/'hybrid_training_history.csv')
    fig, ax=plt.subplots(figsize=(8,4),layout='constrained')
    for value, group in cap.groupby('cap_per_user'):
        ax.plot(group.epoch, group['val_ndcg@10'],label=f'ID-only cap {value:,}')
    ax.plot(h.epoch,h['val_ndcg@10'],label='Hybrid cap 2,000',color='#087F8C',lw=2)
    ax.set(xlabel='Epoch',ylabel='Sampled validation NDCG@10',title='Validation learning curves and early stopping'); ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False); return fig


if __name__ == '__main__':
    dest=ROOT/'docs/figures'; dest.mkdir(parents=True,exist_ok=True)
    for name, fn in [('final_comparison',comparison),('paired_effects',paired),('sparse_targets',sparse),('learning_curves',learning)]:
        fig=fn(); fig.savefig(dest/f'{name}.png',dpi=160,bbox_inches='tight',facecolor='white'); plt.close(fig)
