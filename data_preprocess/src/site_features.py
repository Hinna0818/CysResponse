import hashlib
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train.sites_pred.core25 import STATIC
from .prepare_model_input import by_site, model_input
from .pocket import compute_structure_pocket
from .encode_sites import sequence_features
from .build_cys_structure import FIELDS, annotate_entries, compute_model, select_structures
from .cys_hbond_features import CysHbondCalculator, _mapped_model
from .site_references import (
    ESM_DIR, download_encoder, http_session, local_models, local_sequences, online_models,
    online_sequences,
)


SITE = re.compile(r"((?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
                  r"(?:-[1-9][0-9]*)?)_C([1-9][0-9]*)")
LOCAL_COLUMNS = [name for name in STATIC[5:] if name not in FIELDS]


def read_list(path):
    frame = pd.read_table(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    if frame.columns.tolist() != ["site_id"] or frame.empty:
        raise ValueError("Expected a nonempty TSV with a single site_id column")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Column count differs from header")
    rows = []
    seen = set()
    for line, site in enumerate(frame.site_id, 2):
        match = SITE.fullmatch(site)
        if not match:
            raise ValueError(f"Invalid site on line {line}: {site!r}. Example: P09382_C43")
        if site in seen:
            raise ValueError(f"Duplicate site on line {line}: {site}")
        seen.add(site)
        rows.append((site, match[1], int(match[2])))
    return pd.DataFrame(rows, columns=["site_id", "sequence_id", "cys_position"])


def site_windows(sites, sequences):
    windows = []
    for row in sites.itertuples():
        seq = sequences[row.sequence_id]
        i = row.cys_position - 1
        if i >= len(seq):
            raise ValueError(f"{row.site_id} exceeds sequence length {len(seq)}")
        if seq[i] != "C":
            raise ValueError(f"{row.site_id}: expected C, found {seq[i]}. Check numbering and isoform.")
        windows.append(seq[max(0, i - 15):i + 16])
    hashes = {acc: hashlib.sha256(seq.encode()).hexdigest() for acc, seq in sequences.items()}
    return sites.assign(window_31=windows, upstream_length=(sites.cys_position - 1).clip(upper=15),
                        sequence_sha256=sites.sequence_id.map(hashes))


def local_geometry(name, compressed, sequence, records, positions):
    mapped = [r for r in records if r["structure_status"] == "mapped"]
    if not mapped:
        return {}
    targets = [(r["site_id"], positions[r["site_id"]], r["af_plddt"]) for r in mapped]
    pocket = compute_structure_pocket((compressed, mapped[0]["structure_sha256"], sequence, targets))
    model, residues, start = _mapped_model(compressed, name, sequence)
    hbond = CysHbondCalculator(model)
    values = {}
    for (site, pos, _), row in zip(targets, pocket, strict=True):
        if site != row["site_id"]:
            raise ValueError(f"Pocket site mismatch: {site}")
        row.update(hbond.calculate(residues[pos - start - 1]))
        # Match training geometry precision at tree split thresholds.
        values[site, name] = [float(f"{row[col]:.6g}") for col in LOCAL_COLUMNS]
    return values


def structure_features(sites, sequences, models):
    positions = sites.set_index("site_id").cys_position.to_dict()
    targets = {acc: [(site, positions[site]) for site in group.site_id]
               for acc, group in sites.groupby("sequence_id")}
    records, geometry = [], {}
    for acc, name, compressed in models:
        rows = compute_model((name, compressed, sequences[acc], targets[acc]))
        records.extend(rows)
        geometry.update(local_geometry(name, compressed, sequences[acc], rows, positions))
    table = select_structures(sites, records)
    # Use the same fragment for all features of a site.
    missing = [np.nan] * len(LOCAL_COLUMNS)
    table[LOCAL_COLUMNS] = [geometry[row.site_id, row.structure_model]
                            if row.structure_status == "mapped" else missing
                            for row in table.itertuples()]
    unmapped = table.loc[table.structure_status.ne("mapped"), "site_id"]
    if len(unmapped):
        print(f"No matching structure for {len(unmapped)} sites. First five: {', '.join(unmapped[:5])}",
              file=sys.stderr)
    return table


def build_features(path, reference_dir=None, cache=Path("work/cache")):
    sites = read_list(path)
    accessions = sites.sequence_id.unique().tolist()
    logging.getLogger("propka").setLevel(logging.ERROR)
    print(f"Checking {len(accessions)} UniProt sequences and {len(sites)} sites", flush=True)
    with http_session() as session:
        if reference_dir is None:
            sequences, entries = online_sequences(session, cache, accessions)
        else:
            sequences, entries = local_sequences(reference_dir, accessions)
        sites = site_windows(sites, sequences)
        sites["uniprot_thiol_annotation"] = annotate_entries(sites, entries)
        print("Encoding ESM-2 windows", flush=True)
        if reference_dir is None:
            encoder = download_encoder(session, cache)
            models = online_models(session, cache, accessions)
        else:
            folder = reference_dir / ".environment_check"
            encoder = folder / ESM_DIR
            models = local_models(folder, sequences)
        encoded = sequence_features(sites, encoder)
        print("Computing AlphaFold v6 features", flush=True)
        structure = structure_features(sites, sequences, models)
    table = by_site(encoded).join(by_site(structure.drop(columns="uniprot_thiol_annotation")),
                                  validate="one_to_one")
    return model_input(table)
