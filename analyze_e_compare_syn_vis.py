import numpy as np
import matplotlib.pyplot as plt
from methods.results import load_compare_syn

plt.rcParams['font.family'] = 'monospace'

# (dataset, column title); VD streams (and D0) - filled markers, FO streams - hollow markers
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
    c1, c2, c3 = values
    fo = np.array([drift == 'FO' for _, _, _, drift in streams])

    for m_id in range(8):
        for mask, face, label in ((~fo, cols[m_id], methods_names[m_id]), (fo, 'none', None)):
            style = dict(facecolors=face, edgecolors=cols[m_id], s=8, linewidths=0.5, marker=markers[m_id])
            # c1 x c2
            ax[0, ds_id].scatter(c1[m_id, mask], c2[m_id, mask], label=label, **style)
            # c2 x c3
            ax[1, ds_id].scatter(c2[m_id, mask], c3[m_id, mask], **style)

    ax[0, ds_id].set_title(title, fontsize=10)

    ax[0, ds_id].set_xlabel('Criterion 1 (KC BAC)')
    ax[1, ds_id].set_xlabel('Criterion 2 (KC/UC BAC)')
ax[0, 0].set_ylabel('Criterion 2 (KC/UC BAC)')
ax[1, 0].set_ylabel('Criterion 3 (UC ARI)')

for aa in ax.ravel():
    aa.grid(ls=':')
    aa.spines['top'].set_visible(False)
    aa.spines['right'].set_visible(False)
ax[0, 0].set_xlim(0.0, 1.0) # shared axes
ax[0, 0].set_ylim(0.0, 1.0)
ax[0, 0].set_xticks([0.0, 0.5, 1.0])

handles, labels = ax[0, 0].get_legend_handles_labels()
for face, label in (('k', 'D0, VD'), ('none', 'FO')):
    handles.append(ax[0, 0].scatter([], [], facecolors=face, edgecolors='k', s=8, linewidths=0.5, marker='o'))
    labels.append(label)
blank = plt.Line2D([], [], linestyle='')
groups = [[0], [1, 2, 3], [4, 5], [6, 7], [8, 9]]
n_rows = max(len(g) for g in groups)
handles = [h for g in groups for h in [handles[i] for i in g] + [blank] * (n_rows - len(g))]
labels = [l for g in groups for l in [labels[i] for i in g] + [''] * (n_rows - len(g))]
fig.legend(handles, labels, loc='lower center', ncols=len(groups), frameon=False)

plt.tight_layout(rect=(0, 0.13, 1, 1))
plt.savefig('foo.png')
plt.savefig('figs/compare-syn-vis.png')
plt.savefig('figs/compare-syn-vis.pdf')
