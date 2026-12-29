"""Results of e_compare_syn: VD (virtual drift) and FO (forced overlap) streams read together."""

import os
import re
import numpy as np
from scipy.stats import rankdata

Q_NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
             8: 3.031, 9: 3.102, 10: 3.164}

CRITERIA = ['known_balanced_accuracy', 'known_vs_novel_balanced_accuracy', 'novel_ari']


def load_compare_syn(dataset):
    """Returns names (8 methods), streams (27 of (n_known, n_novel, n_drifts, 'VD' | 'FO' | ''))
    and values (3 criteria x 8 methods x 27 streams), averaged over replications.
    Without drifts VD and FO are the same streams, so D0 is included once.
    None if any of the two result files is missing or not finished."""
    parts = []
    for overlap in ('', '_overlap'):
        path = 'results/e_compare_syn_%s%s.npz' % (dataset, overlap)
        if not os.path.exists(path):
            print('no results, skipped:', path)
            return None
        data = np.load(path)
        if np.isnan(data['known_vs_novel_balanced_accuracy']).any():  # defined for all methods
            print('results not finished, skipped:', path)
            return None
        parts.append(data)
    vd = parts[0]  # names, splits and drifts are the same in both files

    methods_mask = vd['names'] != 'ORCCA_noadapt'
    methods_mask &= vd['names'] != 'ORCA_noadapt'
    names = np.array([re.sub('^ORCA', 'ORCCA', str(n)) for n in vd['names'][methods_mask]])   # results saved under the old name
    # criteria x methods x splits x drifts
    mean_vd, mean_fo = [np.array([np.mean(d[c], axis=-1)[methods_mask] for c in CRITERIA]) for d in parts]

    streams, values = [], []
    for s_id, (n_known, n_novel) in enumerate(vd['splits']):
        for drift, mean in (('VD', mean_vd), ('FO', mean_fo)):
            for d_id, n_drifts in enumerate(vd['n_drift_values']):
                if n_drifts == 0 and drift == 'FO':
                    assert np.array_equal(mean_vd[:, :, s_id, d_id], mean_fo[:, :, s_id, d_id], equal_nan=True)
                    continue
                streams.append((int(n_known), int(n_novel), int(n_drifts), drift if n_drifts else ''))
                values.append(mean[:, :, s_id, d_id])
    return names, streams, np.stack(values, axis=-1)


def mean_ranks(values):
    """Mean rank of each method (methods x streams) and the critical difference of the Nemenyi test."""
    ranks = []
    for vals in values.T:
        defined = ~np.isnan(vals)
        r = np.full(len(vals), np.nan)
        r[defined] = rankdata(-vals[defined])
        ranks.append(r)
    mean_rank = np.mean(ranks, axis=0)
    # CD = q_alpha * sqrt(k (k + 1) / (6 N)); k - ranked methods, N - ranked streams
    k, n = int(np.sum(~np.isnan(mean_rank))), len(ranks)
    cd = Q_NEMENYI[k] * np.sqrt(k * (k + 1) / (6.0 * n)) if k >= 2 else np.nan
    return mean_rank, cd
