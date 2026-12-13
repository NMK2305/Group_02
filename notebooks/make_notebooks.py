"""Generate the Colab notebooks for the ablation experiments.

Run from the repository root: python notebooks/make_notebooks.py
Edit this script, not the generated .ipynb files.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

SETUP_MD = """## Setup (Google Colab)
1. Put the repository on Google Drive at `MyDrive/clustering`, either by uploading the folder or with the clone cell below.
2. Choose **Runtime → Change runtime type → GPU**, then **Runtime → Run all**.

Datasets download to `data/` on first use. Each finished run is cached in `results/runs/<dataset>.json` and pretrained weights in `checkpoints/`, all on Drive. After a disconnect, run the notebook again and it resumes where it stopped. Notebooks share the cache, so a variant computed in one notebook is reused by the others.

Set `SMOKE_TEST = True` to check the whole notebook in a few minutes (1 seed, 20 epochs). Smoke-test runs are cached under different keys and never mix with real results."""

SETUP_CODE = """import os, sys, subprocess
REPO_DIR = '/content/drive/MyDrive/clustering'
REPO_URL = 'https://github.com/eiwik1402/clustering.git'
try:
    from google.colab import drive
    drive.mount('/content/drive')
    if not os.path.exists(REPO_DIR):
        subprocess.run(['git', 'clone', REPO_URL, REPO_DIR], check=True)
except ImportError:  # running locally
    REPO_DIR = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

import torch, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from src import utils as report
from src.model import DEVICE
from src.metrics import summarize
from src.utils import PAPER_DATASETS, SEEDS, TABLE4_VARIANTS, FIG5_VARIANTS, run_variants
print('torch', torch.__version__, '| device:', DEVICE)

SMOKE_TEST = False
SMOKE = dict(n_seeds=1, epochs=20) if SMOKE_TEST else {}"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def save(name, cells):
    notebook = {
        "cells": [cells[0], md(SETUP_MD), code(SETUP_CODE), *cells[1:]],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    (OUT / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


DISCREPANCY_MD = """## Discrepancy analysis
Fill in after the runs. Candidate causes to examine against the numbers above:

1. **Backbone details.** The DCRN paper defers to DFCN. Our AE (128-256-512-20), IGAE (128-256-20), fusion $Z = \\beta Z_g + Z_l$, tanh/LeakyReLU activations and structure weight 0.1 follow the DFCN description, but unstated details may differ.
2. **Unstated hyperparameters.** Whether 0.1 in $\\mathcal N(1, 0.1)$ is a standard deviation or a variance; noise drawn once or every epoch (`resample_noise`); the embedding used for similarity-based edge removal; how the readout $\\mathcal R$ groups nodes; pretraining learning rate and batch size.
3. **Where DICR applies.** Eq. 4 and 7 use only $Z^{v_1}, Z^{v_2}$; we follow the equations.
4. **Pretrained weights.** We pretrain ourselves instead of using the authors' checkpoints.
5. **Reporting protocol.** The paper does not say which epoch it reports. Compare the *final* table (our protocol) with the *best-epoch* table, which selects the epoch with labels.
6. **Large graphs.** On PUBMED and CORAFULL we subsample $\\mathcal L_N$ and the structure term (4096 nodes per epoch) and use fewer seeds.
7. **Randomness and software.** PyTorch 1.8 on an RTX 3090 in the paper vs. the current Colab stack; GPU kernels are not fully deterministic."""

# ---------------------------------------------------------------- 02
save("02_paper_ablation.ipynb", [
    md("""# 02 — Ablation of DICR and propagated regularization (paper Table 4)

**Goal.** Measure the contribution of the two DCRN components on all six benchmarks:
- **D**: Dual Information Correlation Reduction, $\\mathcal L_N + \\mathcal L_F$ (Eq. 5, 8);
- **P**: propagated regularization, $\\gamma\\mathcal L_R = \\gamma\\,JSD(Z, \\tilde A Z)$ (Eq. 10).

| Variant | $\\mathcal L_{REC} + \\lambda\\mathcal L_{KL}$ | $\\gamma\\mathcal L_R$ | $\\mathcal L_N + \\mathcal L_F$ | Views |
|---|---|---|---|---|
| Baseline (DFCN) | ✓ | | | one, $(X, \\hat A)$ |
| Baseline-P | ✓ | ✓ | | one |
| Baseline-D | ✓ | | ✓ | two distorted |
| Baseline-P-D (DCRN) | ✓ | ✓ | ✓ | two distorted |

The paper's baseline is DFCN, which encodes the undistorted graph once. DICR needs two views, so the -D variants use the graph distortion module.

**Settings** (paper, *Parameters Setting*): Adam; lr 1e-3 AMAP, 1e-4 DBLP, 5e-5 ACM, 1e-5 CITE/PUBMED/CORAFULL; α = 0.2 (0.1 for PUBMED); λ = 10; γ = 1e3; K = C; 400 epochs after pretraining (AE and IGAE 30 epochs each, then 100 joint epochs). Results are K-means on $Z$ after the last epoch, averaged over seeds. All variants of a seed share the same pretrained weights."""),
    md("## 1. Run every variant on every dataset\nThe large graphs take the longest; reorder `DATASETS` to run the small ones first."),
    code("""DATASETS = list(PAPER_DATASETS)
display(pd.DataFrame({'seeds': SEEDS}).T[DATASETS])
results = {ds: run_variants(ds, TABLE4_VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Table 4 layout (ours)"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))"""),
    md("## 3. Paper vs. ours with relative error\nRelative error = (ours − paper) / paper × 100."),
    code("""cmp = pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds]) for ds, res in results.items()})
display(cmp)"""),
    md("""### 3.1 Best-epoch protocol (for discussion only)
Many deep graph clustering codebases report the epoch with the highest ACC, which uses labels to pick the epoch. This table shows how much of any gap that protocol explains. It is not a valid unsupervised result."""),
    code("""display(pd.concat({ds: report.comparison_table(res, report.PAPER_TABLE4[ds], 'best') for ds, res in results.items()}))"""),
    md("## 4. Gain over the baseline (points)\nThe paper reports +0.5 to 1.0 for P and +3.63 ACC for D on DBLP."),
    code("""gain = {}
for ds, res in results.items():
    base = summarize(res['Baseline'])
    gain[ds] = pd.DataFrame({v: {m: summarize(r)[m][0] - base[m][0] for m in base} for v, r in res.items() if v != 'Baseline'})
display(pd.concat(gain).round(2))"""),
    md("## 5. Plots"),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Table 4 ablation — {ds.upper()}'); plt.show()
report.curve_chart(results['dblp'], 'ACC', 'DBLP — ACC during training'); plt.show()"""),
    md(DISCREPANCY_MD),
])

# ---------------------------------------------------------------- 03
save("03_dual_reduction.ipynb", [
    md("""# 03 — Sample-level vs. feature-level correlation reduction (paper Figure 5)

**Goal.** Separate the two branches of DICR:
- **S**: sample-level reduction $\\mathcal L_N = \\frac{1}{N^2}\\sum(S^{\\mathcal N} - I)^2$ with $S^{\\mathcal N}_{ij} = \\cos(Z^{v_1}_i, Z^{v_2}_j)$;
- **F**: feature-level reduction $\\mathcal L_F = \\frac{1}{d^2}\\sum(S^{\\mathcal F} - I)^2$ on the readout $\\tilde Z^{v_k} = \\mathcal R((Z^{v_k})^T) \\in \\mathbb R^{d \\times K}$.

Variants: Baseline, Baseline-F, Baseline-S and Baseline-F-S (= Baseline-D of notebook 02, reused from the cache). As in the paper, none uses $\\mathcal L_R$.

Figure 5 prints no numbers. The text states that Baseline-F is worse than Baseline on DBLP and CORAFULL, that Baseline-S beats Baseline on every dataset (+3.60 ACC on DBLP), and that Baseline-F-S is best. We compare those trends and the values available from Table 4."""),
    md("## 1. Run"),
    code("""DATASETS = list(PAPER_DATASETS)
results = {ds: run_variants(ds, FIG5_VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Results and comparison"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))
display(pd.concat({ds: report.comparison_table(res, report.PAPER_FIG5[ds]) for ds, res in results.items()}))"""),
    code("""for ds, res in results.items():
    report.bar_chart(res, f'Figure 5 ablation — {ds.upper()}'); plt.show()"""),
    md("""## 3. Check the paper's qualitative claims
Each cell is True when our mean ACC agrees with the claim."""),
    code("""acc = lambda res, v: summarize(res[v])['ACC'][0]
claims = pd.DataFrame({ds: {
    'S > Baseline': acc(r, 'Baseline-S') > acc(r, 'Baseline'),
    'F-S ≥ S': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-S'),
    'F-S ≥ F': acc(r, 'Baseline-F-S') >= acc(r, 'Baseline-F'),
    'F < Baseline (paper: DBLP, CORAFULL only)': acc(r, 'Baseline-F') < acc(r, 'Baseline'),
} for ds, r in results.items()})
display(claims)"""),
    md(DISCREPANCY_MD + """
8. **Readout.** $\\mathcal R$ is unspecified. We average fixed random groups of about N/K nodes (Figure 3), so $\\mathcal L_F$ depends on that grouping. This is the first suspect if Baseline-F departs from the paper."""),
])

# ---------------------------------------------------------------- 08
save("08_custom_ablation.ipynb", [
    md("""# 08 — Custom ablation: similarity-based vs. random edge removal

**Question (not studied in the paper).** The graph distortion module builds $A^m$ by removing the 10% of edges whose endpoints are least similar in latent space (Eq. 2). Does this similarity criterion matter, or is any 10% edge dropout enough?

| Variant | Edge removal for $A^m$ |
|---|---|
| DCRN (similarity) | lowest cosine similarity of the pretrained embedding, as in the paper |
| DCRN (random) | uniformly random edges, same count |
| DCRN (no removal) | $A^m = \\hat A$ (rate 0), extra control |

Everything else is the full DCRN (Baseline-P-D). Data: DBLP and ACM. DBLP is sparse (3,528 edges) and ACM is denser (13,128), so removing an edge has a different effect on each."""),
    md("## 1. Run"),
    code("""FULL = TABLE4_VARIANTS['Baseline-P-D']
VARIANTS = {
    'DCRN (similarity)': FULL,
    'DCRN (random)': dict(FULL, edge_mode='random'),
    'DCRN (no removal)': dict(FULL, edge_drop=0.0),
}
DATASETS = ['dblp', 'acm']
results = {ds: run_variants(ds, VARIANTS, **SMOKE) for ds in DATASETS}"""),
    md("## 2. Results"),
    code("""for ds, res in results.items():
    display(Markdown(f'**{ds.upper()}**')); display(report.wide_table(res))
    report.bar_chart(res, f'Edge removal strategy — {ds.upper()}'); plt.show()"""),
    md("## 3. Difference from the paper's similarity criterion (points)"),
    code("""diff = {}
for ds, res in results.items():
    ref = summarize(res['DCRN (similarity)'])
    diff[ds] = pd.DataFrame({v: {m: summarize(r)[m][0] - ref[m][0] for m in ref} for v, r in res.items() if v != 'DCRN (similarity)'})
display(pd.concat(diff).round(2))"""),
    md("""### Are the differences larger than seed noise?
A Welch t-test on ACC across seeds, similarity vs. random. With 10 seeds the test has limited power, so report the effect size alongside it."""),
    code("""from scipy.stats import ttest_ind
for ds, res in results.items():
    a = [r['final']['ACC'] for r in res['DCRN (similarity)']]
    b = [r['final']['ACC'] for r in res['DCRN (random)']]
    if len(a) > 1:
        print(ds, ttest_ind(a, b, equal_var=False))"""),
    md("""## 4. Conclusions
Fill in after the runs.
- If random removal matches similarity removal, the benefit of $A^m$ comes from structural perturbation itself, not from the similarity criterion.
- If "no removal" matches both, the edge-masked view adds little beyond feature noise and diffusion.
- Relate the size of the effect to graph density (DBLP vs. ACM)."""),
])

# ---------------------------------------------------------------- 09
save("09_new_dataset.ipynb", [
    md("""# 09 — Transfer to a new dataset: Wiki

Wiki (2,405 nodes, 4,973 features, 11,596 edges, **17 classes**) is not among the paper's benchmarks. It has more classes than any benchmark except CORAFULL, on a small graph, which tests whether DCRN works outside the authors' settings.

The paper gives no settings for Wiki. We reuse the DBLP settings (lr 1e-4, α 0.2, λ 10, γ 1e3) without tuning. We run all Table 4 variants to see whether the ablation conclusions also transfer."""),
    md("## 1. Data"),
    code("""from src.data import load_dataset
g = load_dataset('wiki')
display(pd.DataFrame([{'nodes': g.adjacency.shape[0], 'features': g.features.shape[1], 'edges': g.edges,
                       'classes': int(g.labels.max() + 1)}]))
display(pd.Series(g.labels).value_counts().sort_index().to_frame('nodes per class').T)"""),
    md("## 2. Run the Table 4 variants"),
    code("""results = run_variants('wiki', TABLE4_VARIANTS, **SMOKE)
display(report.wide_table(results))
report.bar_chart(results, 'Wiki'); plt.show()
report.curve_chart(results, 'ACC', 'Wiki — ACC during training'); plt.show()"""),
    md("## 3. Gain over the baseline (points)"),
    code("""base = summarize(results['Baseline'])
display(pd.DataFrame({v: {m: summarize(r)[m][0] - base[m][0] for m in base}
                      for v, r in results.items() if v != 'Baseline'}).round(2))"""),
    md("""## 4. Conclusions
Fill in after the runs. Cite published Wiki results of other methods as reference points, with sources.
- Does DCRN beat the baseline on Wiki, and does the order Baseline < -P < -D < -P-D hold as on the benchmarks?
- Wiki classes are imbalanced: compare ACC with macro F1.
- With 17 clusters, K = C gives readout groups of about 140 nodes. Discuss whether $\\mathcal L_F$ is still informative.
- The untuned learning rate limits the conclusions about transfer."""),
])

print("notebooks written to", OUT)
