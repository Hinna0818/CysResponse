# Offline prediction

Run from the repository root with a local reference directory.

```bash
python predict.py --sites examples/sites.tsv --reference-dir /path/to/project --output predictions.tsv
```

The directory must contain these files.

- `uniprot_data/protein_sequences.tsv` with unique `sequence_id`, `sequence` and `sequence_sha256` columns. Preserve isoform suffixes and hash the exact sequence.
- `.environment_check/human_binding_disulfide.json.gz` with UniProt JSON results including accession, sequence, binding sites and disulfide bonds.
- `.environment_check/esm2_t6_8M_UR50D/` with the [pinned ESM-2 checkpoint and tokenizer](https://huggingface.co/biohub/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df).
- `.environment_check/UP000005640_9606_HUMAN_v6.tar` containing the AlphaFold DB human v6 PDB files.

For precomputed features, run `python predict.py --input features.tsv --output predictions.tsv`. Include `site_id`, `esm2_000` through `esm2_319` and the 20 [static features](../train/sites_pred/core25.py).
