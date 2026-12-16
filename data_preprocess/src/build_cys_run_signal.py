import argparse
import gzip
import hashlib
import json
import platform
import re
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import ahocorasick
import numpy as np
import pandas as pd
from Bio import SeqIO


Q_FIELDS = ["Q.Value", "Global.Q.Value", "Global.PG.Q.Value"]
INTENSITIES = ["Precursor.Normalised", "Precursor.Quantity"]
ANNOTATIONS = ["Protein.Ids", "Stripped.Sequence", "Modified.Sequence", "Precursor.Charge"]


def run_metadata(run_files):
    rows = []
    for run, filename in sorted(run_files):
        path = PureWindowsPath(filename)
        match = re.fullmatch(r"(\d{8})_(?:super_)?(.+?)_?(\d+)_uncalibrated", run)
        date = label = repeat = condition = treatment = ""
        if match:
            date, label, repeat = match.groups()
            control = label.casefold() in {"ctrl", "ctri"}
            condition = "Ctrl" if control else "Exp"
            treatment = "Ctrl" if control else {"i3s": "I3S", "PCOa": "PCOA"}.get(label, label)
        rows.append((run, condition, treatment, label, date, repeat, path.parent.name, filename))
    metadata = pd.DataFrame(rows, columns=["run", "condition", "treatment", "reported_label",
                            "date_from_run_name", "repeat_from_run_name", "source_folder", "file_name"])
    if metadata.run.duplicated().any() or metadata.file_name.duplicated().any():
        raise ValueError("Expected one file per run and one run per file")
    return metadata.sort_values(["date_from_run_name", "treatment", "repeat_from_run_name", "run"])


def map_peptides(candidates, fasta):
    matcher = ahocorasick.Automaton()
    for peptide in candidates["Stripped.Sequence"].unique():
        matcher.add_word(peptide, peptide)
    if not candidates.empty:
        matcher.make_automaton()
    hits = defaultdict(list)
    gene_by_accession = {}
    opener = gzip.open if fasta.suffix == ".gz" else open
    with opener(fasta, "rt") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            if not record.id.startswith("sp|"):
                continue
            protein = record.id.split("|")[1]
            if protein in gene_by_accession:
                raise ValueError(f"Duplicate reference accession: {protein}")
            gene = re.search(r"\bGN=(\S+)", record.description)
            gene_by_accession[protein] = gene.group(1) if gene else None
            sequence = str(record.seq)
            if candidates.empty:
                continue
            for end, peptide in matcher.iter(sequence):
                start = end - len(peptide) + 2
                pos = start + peptide.index("C")
                if sequence[pos - 1] != "C":
                    raise ValueError(f"Invalid cysteine position: {protein} {pos}")
                hits[peptide].append((protein, start, pos))
    if not gene_by_accession:
        raise ValueError("The FASTA must contain reviewed UniProt records with sp|accession| headers")
    rows = []
    for reported, peptide in candidates.itertuples(index=False, name=None):
        matches = hits[peptide]
        own = [hit for hit in matches if hit[0] == reported]
        if reported not in gene_by_accession:
            status = "reported_protein_outside_scope"
        elif not own:
            status = "peptide_absent_from_reported_sequence"
        elif len(own) > 1:
            status = "multiple_positions_in_reported_sequence"
        elif len(matches) > 1:
            status = "shared_across_main_sequences"
        else:
            status = "unique_main_site"
        start, pos = own[0][1:] if status == "unique_main_site" else (None, None)
        rows.append((reported, peptide, peptide.index("C") + 1, status, start, pos,
                     f"{reported}_C{pos}" if pos else None, len(matches)))
    result = pd.DataFrame(rows, columns=["accession", "peptide", "peptide_cys_position", "mapping_status",
                                        "peptide_start", "protein_cys_position", "site_id", "reference_hits"])
    return result.astype({"peptide_start": "Int64", "protein_cys_position": "Int64"}), gene_by_accession


def extract(report):
    fields = ["File.Name", "Run", "Precursor.Id", "Proteotypic", *ANNOTATIONS, *Q_FIELDS, *INTENSITIES]
    counts = Counter()
    sequences = defaultdict(set)
    precursor_ids = set()
    run_files = set()
    annotations = []
    measurements = []
    numeric = {name: float for name in [*Q_FIELDS, *INTENSITIES]}
    for chunk in pd.read_csv(report, sep="\t", usecols=fields, chunksize=75000, keep_default_na=False, dtype=numeric):
        if chunk[["Run", "File.Name", "Precursor.Id", "Stripped.Sequence"]].eq("").any().any():
            raise ValueError("Missing run, file name, precursor ID or stripped sequence")
        run_files.update(chunk[["Run", "File.Name"]].drop_duplicates().itertuples(index=False, name=None))
        precursor_ids.update(chunk["Precursor.Id"].unique())
        mask = pd.Series(True, index=chunk.index)
        stages = [
            ("report", mask),
            ("q_values_le_0.01", chunk[Q_FIELDS].le(0.01).all(axis=1)),
            ("target_marker", chunk["Modified.Sequence"].str.contains("C(238.14297)", regex=False)),
            ("single_cys", chunk["Stripped.Sequence"].str.count("C").eq(1)),
            ("proteotypic", chunk.Proteotypic.eq(1)),
            ("single_accession", chunk["Protein.Ids"].ne("") & ~chunk["Protein.Ids"].str.contains(";", regex=False)),
        ]
        for stage, passes in stages:
            mask = mask & passes
            counts[stage] += int(mask.sum())
            sequences[stage].update(chunk.loc[mask, "Stripped.Sequence"].unique())
        accepted = chunk.loc[mask]
        annotations.append(accepted[["Precursor.Id", *ANNOTATIONS]].drop_duplicates())
        measurements.append(accepted[["Run", "Precursor.Id", *INTENSITIES]])
    if not run_files:
        raise ValueError("Empty report")
    info = pd.concat(annotations, ignore_index=True).drop_duplicates()
    values = pd.concat(measurements, ignore_index=True)
    if info["Precursor.Id"].duplicated().any() or values.duplicated(["Run", "Precursor.Id"]).any():
        raise ValueError("Conflicting precursor annotations or duplicate run/precursor observation")
    if not np.isfinite(values[INTENSITIES]).all().all() or values[INTENSITIES].lt(0).any().any():
        raise ValueError("Invalid precursor intensity")
    return info, values, run_metadata(run_files), counts, sequences, len(precursor_ids)


def summarize(evidence, annotated, runs):
    observations = evidence.merge(annotated[["Precursor.Id", "Stripped.Sequence"]], on="Precursor.Id",
                                  validate="many_to_one")
    groups = observations.groupby(["site_id", "Stripped.Sequence", "Run"], sort=False, observed=True)
    peptide = groups["Precursor.Normalised"].sum().unstack("Run").reindex(columns=runs).sort_index()
    peptide.index.names = ["site_id", "peptide"]
    sites = peptide.groupby(level="site_id").sum(min_count=1)
    support = peptide.groupby(level="site_id").count()
    direct = observations.pivot_table(index="site_id", columns="Run", values="Precursor.Normalised",
                                      aggfunc="sum").reindex(index=sites.index, columns=runs)
    np.testing.assert_allclose(sites, direct, rtol=1e-12, equal_nan=True)
    if not support.eq(0).equals(sites.isna()):
        raise ValueError("Site coverage and missing values disagree")
    return peptide, sites, support


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_final_intensities(intensities, metadata, output, ctrl_date):
    per_run = metadata.set_index("run")[["condition", "treatment", "date_from_run_name"]].copy()
    per_run["sites"] = len(intensities)
    per_run["na_cells"] = intensities.isna().sum()
    per_run["zero_cells"] = intensities.eq(0).sum()
    per_run["positive_cells"] = intensities.gt(0).sum()
    per_run["na_percent"] = 100 * per_run.na_cells / len(intensities)
    per_run.to_csv(output / f"na_by_run_ctrl_{ctrl_date}.tsv", sep="\t", float_format="%.2f")
    rows = []
    for keys, group in per_run.groupby(["condition", "treatment", "date_from_run_name"], sort=True):
        block = intensities[group.index]
        positives = block.gt(0).sum(axis=1)
        rows.append((*keys, len(group), block.size, int(group.na_cells.sum()), int(group.zero_cells.sum()),
                     int(block.isna().all(axis=1).sum()), int(positives.eq(0).sum()), int(positives.eq(1).sum()),
                     int(positives.ge(2).sum()), int(positives.eq(len(group)).sum())))
    groups = pd.DataFrame(rows, columns=["condition", "treatment", "date_from_run_name", "runs", "cells",
                          "na_cells", "zero_cells", "sites_all_na", "sites_zero_positive", "sites_one_positive",
                          "sites_at_least_two_positive", "sites_positive_all_runs"])
    groups["na_percent"] = 100 * groups.na_cells / groups.cells
    groups.to_csv(output / f"na_by_group_ctrl_{ctrl_date}.tsv", sep="\t", index=False, float_format="%.2f")


def build(report, fasta, output, ctrl_date=None):
    sources = [report, fasta]
    initial_stats = [p.stat() for p in sources]
    info, values, metadata, counts, sequences, n_precursors = extract(report)
    candidates = info[ANNOTATIONS[:2]].drop_duplicates().sort_values(ANNOTATIONS[:2])
    mapping, gene_by_accession = map_peptides(candidates, fasta)
    unique = mapping.loc[mapping.mapping_status.eq("unique_main_site")]
    annotated = info.merge(unique, left_on=ANNOTATIONS[:2], right_on=["accession", "peptide"],
                           how="inner", validate="many_to_one")
    evidence = values.merge(annotated[["Precursor.Id", "site_id"]], on="Precursor.Id", validate="many_to_one")
    peptide, sites, support = summarize(evidence, annotated, metadata.run.tolist())
    counts["unique_reference_position"] = len(evidence)
    sequences["unique_reference_position"] = set(unique.peptide)
    previous = counts["report"]
    flow = []
    for stage, retained in counts.items():
        flow.append((stage, retained, previous - retained, len(sequences[stage])))
        previous = retained
    summary = {
        "report": {"name": report.name, "sha256": sha256(report)},
        "reference_fasta": {"name": fasta.name, "sha256": sha256(fasta), "reviewed_entries": len(gene_by_accession)},
        "script_sha256": sha256(Path(__file__)), "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "biopython", "pyahocorasick"]},
        "candidate_accession_peptide_pairs": len(mapping),
        "input_precursor_ids": n_precursors,
        "mapping_status_counts": {k: int(v) for k, v in mapping.mapping_status.value_counts().items()},
        "accepted_precursor_observations": len(evidence), "accepted_precursor_ids": len(annotated),
        "site_peptide_pairs": len(peptide), "unique_sites": len(sites), "runs": len(metadata),
        "sites_with_multiple_peptides": int(peptide.groupby(level="site_id").size().gt(1).sum()),
        "sites_with_multiple_peptides_in_one_run": int(support.gt(1).any(axis=1).sum()),
        "observed_site_run_cells": int(sites.count().sum()), "missing_site_run_cells": int(sites.isna().sum().sum()),
        "measured_zero_cells": int(sites.eq(0).sum().sum()),
    }
    for path, old in zip(sources, initial_stats):
        current = path.stat()
        if (old.st_ino, old.st_size, old.st_mtime_ns) != (current.st_ino, current.st_size, current.st_mtime_ns):
            raise ValueError(f"Input changed during processing: {path}")
    metadata.to_csv(output / "run_metadata.tsv", sep="\t", index=False)
    mapping.to_csv(output / "peptide_mapping.tsv", sep="\t", index=False)
    annotated[["site_id", "Precursor.Id", *ANNOTATIONS]].to_csv(output / "precursor_annotations.tsv", sep="\t", index=False)
    evidence.to_csv(output / "site_precursor_observations.tsv.gz", sep="\t", index=False,
                    compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
    sites.to_csv(output / "site_run_normalised_sum.tsv", sep="\t", na_rep="NA")
    if ctrl_date is not None:
        ctrl_runs = metadata.loc[metadata.condition.eq("Ctrl") & metadata.date_from_run_name.eq(ctrl_date), "run"].tolist()
        if not ctrl_runs:
            raise ValueError(f"No control runs found for {ctrl_date}")
        final = sites.loc[sites[ctrl_runs].gt(0).any(axis=1)].copy()
        audit_final_intensities(final, metadata, output, ctrl_date)
        accessions = final.index.str.rsplit("_C", n=1).str[0]
        final.insert(0, "gene_symbol", [gene_by_accession[acc] for acc in accessions])
        # 按 accession 补充已核实的基因归属，保留 FASTA 中已有的标注。
        annotation_sources = {}
        missing = (accessions == "Q6ZSR9") & final.gene_symbol.isna()
        for site in final.index[missing]:
            final.at[site, "gene_symbol"] = "AAK1"
            annotation_sources[site] = {
                "gene_symbol": "AAK1", "ncbi_gene": "22848", "protein_ontology": "PR:Q6ZSR9",
            }
        filename = f"cys_site_intensity_final_ctrl_{ctrl_date}.tsv"
        final.to_csv(output / filename, sep="\t", na_rep="NA")
        summary["final_matrix"] = {
            "file": filename, "control_runs": ctrl_runs, "sites": len(final),
            "supplemental_gene_annotations": annotation_sources,
            "sites_removed": len(sites) - len(final), "sites_missing_gene_symbol": int(final.gene_symbol.isna().sum()),
        }
    support.to_csv(output / "site_run_peptide_count.tsv", sep="\t")
    peptide.to_csv(output / "site_peptide_run_normalised_sum.tsv", sep="\t", na_rep="NA")
    pd.DataFrame(flow, columns=["stage", "retained_observations", "removed_at_stage", "distinct_stripped_sequences"]
                 ).to_csv(output / "filter_flow.tsv", sep="\t", index=False)
    summary["output_sha256"] = {p.name: sha256(p) for p in sorted(output.iterdir())}
    (output / "processing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build a Cys-by-run intensity matrix from DIA-NN and a UniProt main FASTA.")
    parser.add_argument("--report", required=True, type=Path, help="DIA-NN report.tsv")
    parser.add_argument("--fasta", required=True, type=Path, help="UniProt main FASTA (.fasta or .fasta.gz)")
    parser.add_argument("--outdir", type=Path, default=Path("cys_run_signal"), help="Output directory (default: cys_run_signal)")
    parser.add_argument("--ctrl-date", help="Also export sites positive in any Ctrl run on this YYYYMMDD date, with gene symbols")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cys-build-", dir=args.outdir) as directory:
        pending = Path(directory)
        summary = build(args.report, args.fasta, pending, args.ctrl_date)
        files = [*sorted(summary["output_sha256"]), "processing_summary.json"]
        if any((args.outdir / name).resolve() in {args.report.resolve(), args.fasta.resolve()} for name in files):
            raise ValueError("Output filename conflicts with an input")
        # 仅在发布文件时加锁，最后写入记录本次输出校验值的清单。
        lock = args.outdir / ".cys-publish.lock"
        lock.mkdir()
        try:
            for name in files:
                (pending / name).replace(args.outdir / name)
        finally:
            lock.rmdir()
    print(f"{summary['unique_sites']:,} Cys sites x {summary['runs']} runs in {args.outdir}")


if __name__ == "__main__":
    main()
