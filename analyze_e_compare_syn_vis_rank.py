import numpy as np
import matplotlib.pyplot as plt
from methods.results import load_compare_syn, mean_ranks

plt.rcParams['font.family'] = 'monospace'

# (dataset, column title); common ranks of VD and FO streams
datasets = [('tabular', 'tabular'),
            ('cifar', 'cifar'),
            ('fashion_mnist', 'fashion-mnist')]
results = [(title, load_compare_syn(ds)) for ds, title in datasets]
results = [r for r in results if r[1] is not None]

fig, ax = plt.subplots(2,len(results),figsize=(2.3*len(results),5.4), sharex=1, sharey=1, squeeze=False)

cols = ['r', 
        'cornflowerblue','cornflowerblue','cornflowerblue',
        'brown','brown',
        'forestgreen', 'forestgreen']

markers=['X',
         '^', 'o', 's',
         '^', 'o',
         '^', 'o',]

for ds_id, (title, (methods_names, streams, values)) in enumerate(results):
    print(title, methods_names, values.shape) # 3 (criteria) x 8 (methods) x 27 (streams)

    # one rank over VD and FO streams
    (rank_c1, cd_c1), \
    (rank_c2, cd_c2), \
    (rank_c3, cd_c3) = [mean_ranks(v) for v in values]

    for m_id in range(8):
        if ds_id == 0:
            ax[0, 0].scatter([], [], label=methods_names[m_id], color=cols[m_id], s=25, marker=markers[m_id])

        # c1 x c2
        ax[0, ds_id].scatter(rank_c1[m_id], rank_c2[m_id], color=cols[m_id], s=25, marker=markers[m_id])
        # c2 x c3
        ax[1, ds_id].scatter(rank_c2[m_id], rank_c3[m_id], color=cols[m_id], s=25, marker=markers[m_id])
        # ranges CD
        for row, (x, y, cdx, cdy) in enumerate(((rank_c1[m_id], rank_c2[m_id], cd_c1, cd_c2),
                                                (rank_c2[m_id], rank_c3[m_id], cd_c2, cd_c3))):
            if np.isnan(x) or np.isnan(y):
                continue
            ax[row, ds_id].plot([x - cdx, x + cdx], [y, y], ls='--', lw=1, color=cols[m_id], alpha=0.6)
            ax[row, ds_id].plot([x, x], [y - cdy, y + cdy], ls='--', lw=1, color=cols[m_id], alpha=0.6)

    ax[0, ds_id].set_title(title, fontsize=10)

    ax[0, ds_id].set_xlabel('Mean rank Criterion 1')
    ax[1, ds_id].set_xlabel('Mean rank Criterion 2')
ax[0, 0].set_ylabel('Mean rank Criterion 2')
ax[1, 0].set_ylabel('Mean rank Criterion 3')

for aa in ax.ravel():
    aa.grid(ls=':')
    aa.spines['top'].set_visible(False)
    aa.spines['right'].set_visible(False)
ax[0, 0].set_xlim(8.5, 0.5)
ax[0, 0].set_ylim(8.5, 0.5)

handles, labels = ax[0, 0].get_legend_handles_labels()
blank = plt.Line2D([], [], linestyle='')
groups = [[0], [1, 2, 3], [4, 5], [6, 7]]
n_rows = max(len(g) for g in groups)
handles = [h for g in groups for h in [handles[i] for i in g] + [blank] * (n_rows - len(g))]
labels = [l for g in groups for l in [labels[i] for i in g] + [''] * (n_rows - len(g))]
fig.legend(handles, labels, loc='lower center', ncols=len(groups), frameon=False)

plt.tight_layout(rect=(0, 0.13, 1, 1))
plt.savefig('foo.png')
plt.savefig('figs/compare-syn-vis_rank.png')
plt.savefig('figs/compare-syn-vis_rank.pdf')
