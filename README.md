<div align="center">

# VISTA

**Rethinking Progress in Attribute-Missing Graph Clustering**<br>
A Benchmark and a Simple Scalable Framework

**17 datasets** &nbsp; / &nbsp; **32 baselines** &nbsp; / &nbsp; **4 metrics**

[Quick start](#quick-start) &nbsp; &middot; &nbsp; [Datasets](#datasets) &nbsp; &middot; &nbsp; [Presets](#presets) &nbsp; &middot; &nbsp; [Baselines](#baselines) &nbsp; &middot; &nbsp; [Evaluation](#evaluation) &nbsp; &middot; &nbsp; [Citation](#citation)

</div>

VISTA first propagates available attributes to missing nodes. A shared encoder then learns to predict the same prototypes from two views of the graph. KMeans clusters the resulting node representations.

This release covers the 17 datasets with comparisons across all four baseline families. It contains training and evaluation code, not precomputed results.

## Quick start

Use Python 3.12 and install a PyTorch build compatible with your hardware. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m vista.train --dataset Cora --seed 42
```

The first run downloads Cora if needed. VISTA selects CUDA when available. Use `--device cpu` to run on the CPU.

To run all five benchmark seeds:

```bash
for seed in 41 42 43 44 45; do
  python -m vista.train --dataset Cora --seed "$seed"
done
```

## Datasets

The [loader](vista/data.py) uses `./data` by default. Set `VISTA_DATA_ROOT` to reuse an existing data directory.

| Source | Datasets | Preparation |
| :-- | :-- | :-- |
| PyTorch Geometric | Cora, CiteSeer, DBLP, PubMed, Photo, BlogCatalog, CoraFull, Computers, CS, Physics | Downloaded on first use |
| Feature arrays | USPS, HHAR | Downloaded with gdown, then converted to 3-neighbor graphs |
| Local NumPy files | ACM, UAT, EAT, BAT | Provide `acm/acm_feat.npy`, `acm/acm_adj.npy`, `acm/acm_label.npy` and use the same lowercase pattern for each dataset |
| Local PyG graph | Wiki | Provide a trusted `wiki/processed/data.pt` with `x`, `edge_index` and `y` |

## Presets

Each dataset selects a [preset](vista/presets.py) automatically. Explicit command-line options override the corresponding defaults. Use `python -m vista.train --help` to list them.

| Dataset | Norm | Recovery | Smoothing | PCA | Width | LR | Temp | Drop | Mix |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Cora | standard | 1 | 9 | 800 | auto | 0.00001 | 0.3 | 0.1 | 0.7 |
| CiteSeer | none | 2 | 5 | off | auto | 0.001 | 0.3 | 0.2 | 0.5 |
| DBLP | none | 3 | 9 | 800 | auto | 0.0001 | 0.3 | 0.1 | 0.7 |
| PubMed | row_l2 | 1 | 22 | off | auto | 0.001 | 0.3 | 0.1 | 0.7 |
| Photo | row_l1 | 3 | 4 | off | auto | 0.005 | 1 | 0.1 | 0.5 |
| BlogCatalog | row_l2 | 1 | 1 | 256 | auto | 0.0005 | 0.2 | 0.3 | 0.9 |
| USPS | standard | 1 | 200 | off | auto | 0.001 | 0.5 | 0.3 | 0.9 |
| HHAR | row_l2 | 1 | 90 | off | auto | 0.001 | 0.3 | 0.3 | 0.9 |
| EAT | standard | 1 | 13 | off | 384 | 0.003 | 0.2 | 0.1 | 0.7 |
| BAT | standard | 1 | 15 | off | auto | 0.001 | 0.3 | 0.1 | 0.7 |
| CoraFull | standard | 2 | 7 | 550 | 1024 | 0.001 | 0.3 | 0.1 | 0.7 |
| Computers | none | 3 | 4 | off | auto | 0.0015 | 0.7 | 0.075 | 0.8 |
| CS | row_l2 | 2 | 5 | 256 | auto | 0.0015 | 0.3 | 0.1 | 0.5 |
| Physics | none | 2 | 18 | 500 | auto | 0.003 | 0.3 | 0.4 | 0.7 |
| Wiki | row_l2 | 1 | 2 | off | auto | 0.001 | 0.5 | 0 | 0.7 |
| UAT | standard | 1 | 8 | off | auto | 0.001 | 0.5 | 0.1 | 0.9 |
| ACM | standard | 3 | 2 | off | auto | 0.001 | 0.3 | 0.1 | 0.7 |

**Width** defaults to the feature dimension after preprocessing. **Drop** is the feature dropout rate and **Mix** is the weight of the propagated view. The presets also specify graph direction, checkpoint selection, distance and embedding fusion. Photo, Computers and ACM add a residual term. BlogCatalog, USPS, HHAR and Wiki concatenate features. The other datasets use the normalized mean of the two encoder outputs directly.

## Baselines

Use the lowercase method identifier with the [launcher](baselines/runner.py). Add `--dry_run` to inspect a command or pass method-specific arguments after `--`.

```bash
python -m pip install pyagc==1.1.1
python -m baselines.runner --method ssgc --dataset Cora --seed 42
python -m baselines.runner --method pmagc --dataset Cora --seed 42 --dry_run
```

| Family | Method identifiers |
| :-- | :-- |
| Attribute-missing clustering | `amgc` `mvcg` `ammgc` `pmagc` `cgir` `csagc` `hyperae` `hcnpai` |
| [Conventional clustering](baselines/complete_attribute) | `sdcn` `dfcn` `dcrn` `hsan` `thesaurus` `dgac` `ragc` `coco` |
| [Scalable clustering](baselines/scalable_agc) | `magi` `dinknet` `s3gc` `ggd` `ssgc` `sagsc` `ms2cag` `ancka` |
| [Attribute completion](baselines/generative_missing) | `svga` `tdar` `migdiff` `mate` `amer` `sat` `itr` `pcfi` |

<details>
<summary><b>Method-specific dependencies and upstream sources</b></summary>

The base requirements target VISTA. Scalable clustering uses [PyAGC](https://github.com/Cloudy1225/PyAGC). Some adapters need CUDA, and ANCKA requires CuPy and FAISS for its approximate-neighbor path. The optional MVCG GCN encoder uses DGL.

Clone only the sources needed by your selected adapters. The paths below are relative to the repository root.

```bash
git clone https://github.com/yueliu1999/HSAN.git baselines/upstream/HSAN
git clone https://github.com/TianxiangZhao0474/RAGC.git baselines/upstream/RAGC
git clone https://github.com/juweipku/CoCo.git baselines/upstream/CoCo
git clone https://github.com/bwdeng20/THESAURUS.git baselines/upstream/THESAURUS
git clone https://github.com/kkkkk001/DGAC.git baselines/upstream/DGAC
git clone https://github.com/gongyguo/ANCKA.git baselines/upstream/ANCKA
```

Please cite the original methods and follow the licenses of their upstream implementations.

</details>

## Evaluation

- **Masking.** The default missing rate is 60% of nodes. VISTA fits feature normalization before masking. AMGC uses its native NumPy split for uniform missingness, so matching seeds do not guarantee identical masks across methods.
- **Metrics.** ACC and Macro-F1 use Hungarian alignment. NMI uses arithmetic normalization. Per-epoch VISTA logs show percentages, while the final metrics dictionary contains fractions.
- **Checkpoint selection.** The VISTA loss does not use labels. The benchmark presets use ground-truth labels to select an epoch from evaluations every five epochs over 400 epochs. The criterion is ACC except for Photo (NMI), Wiki (mean NMI and ARI), and USPS and HHAR (mean of all four metrics). Use `--selection_metric last` to evaluate only the final epoch without label-based selection.
- **Numerical reproducibility.** The Cora run was checked with Python 3.12, PyTorch 2.11.0, PyG 2.8.0 and scikit-learn 1.9.0. CPU thread settings, PCA and hardware can affect results even with a fixed seed.

## Citation

If you use VISTA or the benchmark in your research, please cite our [ICLR 2027 paper](https://openreview.net/forum?id=oxLYdtXQQA).

```bibtex
@inproceedings{xie2027rethinking,
  title     = {Rethinking Progress in Attribute-Missing Graph Clustering: A Benchmark and a Simple Scalable Framework},
  author    = {Xie, Hengjie and Liu, Hui and Chen, Qiang and Zheng, Zijian and
               Ma, SiYuan and Li, Zengyang and Zeng, Zhigang and Chen, Yi and Su, Xiu},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=oxLYdtXQQA}
}
```
