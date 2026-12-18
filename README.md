<h1 align="center">CysResponse</h1>

<p align="center">
  <strong>Predicting metabolite-induced changes in cysteine labeling with competitive ABPP</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#predict-your-own-sites">Input format</a> ·
  <a href="#interpret-the-results">Results</a> ·
  <a href="docs/preprocessing.md">Offline prediction</a>
</p>

![CysResponse workflow for predicting cysteine labeling responses](docs/CysResponse_v1.png)

CysResponse ranks human cysteine sites by how likely they are to show **at least a 50% decrease in IA-alkyne labeling** after metabolite treatment compared with the control (log₂FC ≤ −1). The models learn from competitive activity-based protein profiling (ABPP) experiments.

Each metabolite has its own trained [CorePlus25 model](train/sites_pred/core25.py). All seven [weight files](weights/) are included. To make predictions, you only need UniProt accessions and cysteine positions.

**Supported metabolites** · `IDA` · `I3S` · `5HTP` · `CAA` · `CDCA` · `DCA` · `FA`

## Quick start

Use **Python 3.11**. On macOS, install the Xcode Command Line Tools and OpenMP (`brew install libomp`). On Linux, install a C compiler, Python development headers and the OpenMP runtime.

```bash
git clone https://github.com/Hinna0818/CysResponse.git
cd CysResponse
python3.11 -m venv work/venv
source work/venv/bin/activate
python -m pip install -r requirements.txt
```

Verify the weights and run the [two-site example](examples/sites.tsv) from the repository root.

```bash
python predict.py --check
python predict.py --sites examples/sites.tsv --output work/example.tsv
```

The example produces **14 predictions** in `work/example.tsv`, one for each combination of two sites and seven metabolites. Choose a fresh output path for each run to avoid overwriting previous results.

> [!NOTE]
> The first run downloads [ESM-2 8M](https://huggingface.co/biohub/esm2_t6_8M_UR50D) and queries [UniProt](https://www.uniprot.org/) and [AlphaFold DB](https://alphafold.ebi.ac.uk/) by protein accession. Site positions and predictions stay on your machine. For sensitive protein lists, use [offline prediction](docs/preprocessing.md).

## Predict your own sites

Save your list as `my_cys.tsv`, a UTF-8 tab-separated file with a single column named `site_id`.

```tsv
site_id
P09382_C43
P09382_C3
```

In `P09382_C43`, **P09382** is the UniProt accession and **43** is the position of the cysteine, counting from 1 in the full protein sequence. For an isoform, keep the accession suffix and use that isoform’s numbering. The program stops if a site is duplicated, falls outside the sequence or maps to a residue other than cysteine.

**Run all seven models**

```bash
python predict.py --sites my_cys.tsv --output predictions.tsv
```

**Run a single model**

```bash
python predict.py --sites my_cys.tsv --metabolite IDA --output ida.tsv
```

<details>
<summary><strong>Cache, offline references and precomputed features</strong></summary>

| Option | When to use it |
| --- | --- |
| `--cache-dir PATH` | Store downloads outside the default `work/cache/` directory. |
| `--reference-dir PATH` | Read local UniProt sequences, annotations, ESM-2 weights and AlphaFold v6 structures without network access. |
| `--input features.tsv` | Supply a complete feature table in place of `--sites` to skip feature extraction. |

Online records can change as databases are updated. To reproduce a run, keep the reference files you used. See the [reference directory layout and feature requirements](docs/preprocessing.md).

</details>

## Interpret the results

**Rank sites within each metabolite** by sorting `score_Consensus2_ens5` from highest to lowest. The table shows the two IDA predictions from the example, sorted by score and rounded to three decimals.

| site_id | metabolite | score_Consensus2_ens5 | prob_Consensus2_ens5 |
| --- | --- | ---: | ---: |
| P09382_C3 | IDA | 0.665 | 0.177 |
| P09382_C43 | IDA | −0.411 | 0.103 |

- **Score** ranks candidates for follow-up. Its units differ from log₂FC.
- **Probability** estimates the chance of log₂FC ≤ −1 using calibration fitted to out-of-fold training predictions. Calibration on previously unmeasured sites still requires independent validation.

The model combines ESM-2 sequence features with local chemical and structural features. If a site lacks a matching AlphaFold v6 structure or its pLDDT is below 50, the model treats all 15 local structural features as missing.

> [!IMPORTANT]
> Reduced IA-alkyne labeling can reflect competition or changes in cysteine accessibility. A prediction alone cannot establish direct covalent modification by a metabolite.
