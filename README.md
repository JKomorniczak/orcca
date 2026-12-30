# ORCCA — Open-world Reconstruction-based Classifier with Concept Drift Adaptation

### Abstract
Data stream processing has become central to modern machine learning applications, with *concept drifts* and *novel class appearances* posing the primary challenges faced by recognition methods. Adapting to concept drifts while also being able to detect novel classes and distinguish groups of unknown observations can be seen as a step towards effective method employment in an open-world setting. This work proposes a classification method that can detect and learn the distributions of new, unknown classes, as well as adapt to concept drifts once the distribution of known classes shifts. The proposed method uses the autoencoders' reconstruction errors and the KDE that models their distribution. The autoencoders incrementally adapt via self-supervised weight fine-tuning, resulting in continuous adjustment to evolving concepts. Conducted experiments used a diverse set of synthetic data streams, embeddings of real-world static CIFAR and Fashion-MNIST datasets arranged into streams to simulate concept drifts and the emergence of unknowns, as well as real-world datasets where novelty is observed. The methodology was compared with state-of-the-art approaches with three-criterion recognition quality assessment and resource consumption evaluation. The results indicate that the proposed method is competitive with reference approaches in stationary environments and achieves the best recognition of novel classes, particularly under virtual concept drift.

### Repository

| path | content |
|---|---|
| `methods/ORCCA.py` | ORCCA method |
| `methods/ORCCA_ablation.py` | ORCCA with switchable mechanisms, used only in ablation experiments |
| `methods/streams.py` | synthetic streams, generated with [OWDSG](https://pypi.org/project/owdsg/) |
| `methods/evaluation.py` | three evaluation criteria |
| `methods/compare.py` | stream grid, method settings |
| `methods/cost.py` | time and state-size measurement |
| `methods/embeddings.py`, `methods/real_data.py` | tools for generating CIFAR-10 and Fashion-MNIST ResNet-18 embeddings, loading Covertype, KDD '99, PAMAP2 |
| `methods/minas.py`, `ecsminerwf.py`, `echo.py`, `stream_clustering.py`, `baselines.py` | reference methods, based on `streamndr` and `river` libraries |
| `e_*.py` | experiments |
| `analyze_*.py` | analysis of the results |
| `results` | results of experiments as `.npz` |
| `figs`, `tables` | figures and tables based on results |

### Experiments

| experiment | streams | analysis |
|---|---|---|
| `e_compare_syn_experiment.py` | tabular, CIFAR-10 Fashion-MNIST; K2+N8, K4+N6, K6+N2; 0, 1, 3, 5, 7 drifts; 10 replications | `analyze_e_compare_syn.py`, `analyze_e_compare_syn_vis.py`, `analyze_e_compare_syn_vis_rank.py` |
| `e_compare_real.py` | Covertype, KDD'99 (10%), PAMAP2 | `analyze_e_compare_real.py` |
| `e_ablation_experiment.py` | tabular streams of `e_compare_syn` | `analyze_e_ablation.py` |
| `e_ablation_experiment_real.py` | Covertype | `analyze_e_ablation_real.py` |
| `e_resources_experiment.py` | tabular; K3 + N0, N3, N5; 0, 2, 4 drifts; 5 replications | `analyze_e_resources.py`, `analyze_e_resources_vis.py` |

Two types of smooth concept drift are used (OWSDG):
- **VD** (virtual drift) -- each known class is translated in a random direction,
- **FO** (forced overlap) -- pairs of known classes gradually exchange their locations.

### Runing experiments

```
python e_compare_real.py
```