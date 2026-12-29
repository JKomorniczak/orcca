import numpy as np
from tabulate import tabulate
from methods.results import load_compare_syn, mean_ranks

# VD (virtual drift) and FO (forced overlap) streams in one table, with a common mean rank
datasets = ['tabular', 'cifar', 'fashion_mnist']

for ds in datasets:
    results = load_compare_syn(ds)
    if results is None:
        continue
    methods_names, streams, values = results
    print(ds, methods_names, values.shape) # 3 (criteria) x 8 (methods) x 27 (streams)

    for metric_id in range(3):
        rows = []
        for stream_id, (n_known, n_novel, n_drifts, drift) in enumerate(streams):
            row = ["K%i | N%i | D%i%s" % (n_known, n_novel, n_drifts, ' | ' + drift if drift else '')]
            for value in values[metric_id, :, stream_id]:
                row.append('---' if np.isnan(value) else np.round(value, 3))
            rows.append(row)

        mean_rank, cd = mean_ranks(values[metric_id])
        rows.append(['mean rank (CD=%.2f)' % cd] + ['---' if np.isnan(x) else np.round(x, 2) for x in mean_rank])
        print(metric_id, rows[-1])

        tab = tabulate(rows, headers=['stream'] + list(methods_names), tablefmt='latex')
        with open('tables/data_%s_metric_%i.tex' % (ds, metric_id), 'w') as file:
            file.write(tab)
