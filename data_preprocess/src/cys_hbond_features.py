import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import Bio
import numpy as np
import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import NeighborSearch, PDBParser
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / ".environment_check/UP000005640_9606_HUMAN_v6.tar"
OUT = ROOT / "data_preprocess/cys_embedding"
METHOD = "protein_potential_hbond_v1"
RADII = {"5a": 5.0, "7p5a": 7.5}
ROLES = ("donor_backbone", "acceptor_backbone", "donor_sidechain", "acceptor_sidechain")
# 原子身份规则描述潜在作用；His 两个氮的角色取可能互变异构体的并集。
DONORS = {
    "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"}, "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"}, "LYS": {"NZ"}, "SER": {"OG"},
    "THR": {"OG1"}, "TRP": {"NE1"}, "TYR": {"OH"}, "CYS": {"SG"},
}
ACCEPTORS = {
    "ASN": {"OD1"}, "ASP": {"OD1", "OD2"}, "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"}, "HIS": {"ND1", "NE2"}, "SER": {"OG"},
    "THR": {"OG1"}, "TYR": {"OH"}, "MET": {"SD"}, "CYS": {"SG"},
}
FEATURES = [name for label in RADII for name in (
    f"hbond_n_heavy_{label}",
    *(f"hbond_n_{role}_{label}" for role in ROLES),
    *(f"hbond_fraction_{role}_{label}" for role in ROLES),
)]


class CysHbondCalculator:
    def __init__(self, model):
        self.model = model
        self.atoms = []
        for residue in model.get_residues():
            if residue.id[0] != " ":
                continue
            if residue.resname not in protein_letters_3to1:
                raise ValueError(f"Unsupported protein residue: {residue.full_id}")
            if residue.is_disordered():
                raise ValueError(f"Alternate conformations require explicit selection: {residue.full_id}")
            for atom in residue:
                if atom.element in {"H", "D"}:
                    continue
                if atom.element not in {"C", "N", "O", "S"} or not np.isfinite(atom.coord).all():
                    raise ValueError(f"Invalid protein heavy atom: {atom.full_id}")
                self.atoms.append(atom)
        if not self.atoms:
            raise ValueError("No standard protein heavy atoms found")
        self.neighbors = NeighborSearch(self.atoms)
        # 几何二硫键中的 SG 单独排除，避免将其作为游离巯基供体/受体。
        sulfurs = [a for a in self.atoms if a.name == "SG" and a.parent.resname == "CYS"]
        self.disulfide_sulfurs = set()
        if sulfurs:
            for left, right in NeighborSearch(sulfurs).search_all(2.5):
                if left.parent != right.parent:
                    self.disulfide_sulfurs.update((left, right))

    def atom_roles(self, atom):
        residue = atom.parent
        name = residue.resname
        roles = []
        if atom.name == "N" and name != "PRO":
            roles.append("donor_backbone")
        if atom.name in {"O", "OXT"}:
            roles.append("acceptor_backbone")
        if atom not in self.disulfide_sulfurs:
            if atom.name in DONORS.get(name, set()):
                roles.append("donor_sidechain")
            if atom.name in ACCEPTORS.get(name, set()):
                roles.append("acceptor_sidechain")
        return roles

    def calculate(self, residue):
        if residue.parent.parent is not self.model:
            raise ValueError("Target residue belongs to a different model")
        if residue.resname != "CYS" or "SG" not in residue:
            raise ValueError(f"Target must be CYS with an SG atom: {residue.full_id}")
        output = {}
        for label, radius in RADII.items():
            atoms = [a for a in self.neighbors.search(residue["SG"].coord, radius)
                     if a.parent != residue]
            counts = dict.fromkeys(ROLES, 0)
            for atom in atoms:
                for role in self.atom_roles(atom):
                    counts[role] += 1
            output[f"hbond_n_heavy_{label}"] = len(atoms)
            for role, count in counts.items():
                output[f"hbond_n_{role}_{label}"] = count
                output[f"hbond_fraction_{role}_{label}"] = count / len(atoms) if atoms else np.nan
        return output


def calculate_cys_hbond_features(pdb_path, residue_number, chain_id="A", insertion_code=" "):
    """Return SG-centered descriptors using PDB residue numbering (one model)."""
    path = Path(pdb_path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(path.name, handle)
    model, = structure.get_models()
    residue = model[chain_id][(" ", int(residue_number), insertion_code)]
    return CysHbondCalculator(model).calculate(residue)


def _mapped_model(compressed, model_name, sequence):
    structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(
        model_name, io.StringIO(gzip.decompress(compressed).decode("ascii")))
    model, = structure.get_models()
    chain, = model.get_chains()
    residues = list(chain)
    observed = "".join(seq1(r.resname, custom_map={"SEC": "U", "PYL": "O"}) for r in residues)
    start = sequence.find(observed)
    if start < 0 or sequence.find(observed, start + 1) != -1:
        raise ValueError(f"Model sequence does not map uniquely: {model_name}")
    return model, residues, start


def get_cys_hbond_features(protein_id, positions, archive=ARCHIVE):
    """Return a DataFrame for canonical 1-based Cys positions from the local AF archive."""
    positions = list(positions)
    if not positions or any(not isinstance(p, (int, np.integer)) or p < 1 for p in positions):
        raise ValueError("positions must contain positive integers")
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate positions")
    reference = pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t",
                            usecols=["sequence_id", "sequence"])
    entries = reference.loc[reference.sequence_id.eq(protein_id), "sequence"]
    if len(entries) != 1:
        raise ValueError(f"Protein ID must match one reference sequence: {protein_id}")
    sequence = entries.iloc[0]
    if any(p > len(sequence) or sequence[p - 1] != "C" for p in positions):
        raise ValueError("Every position must identify a Cys in the reference sequence")
    selected = {}
    with tarfile.open(archive, "r:") as source:
        for member in source:
            if not (member.name.startswith(f"AF-{protein_id}-F") and member.name.endswith("-model_v6.pdb.gz")):
                continue
            compressed = source.extractfile(member).read()
            name = member.name.removesuffix(".pdb.gz")
            model, residues, start = _mapped_model(compressed, name, sequence)
            calculator = None
            for position in positions:
                if not start < position <= start + len(residues):
                    continue
                margin = min(position - start - 1, start + len(residues) - position)
                prior = selected.get(position)
                if prior and (-margin, name) >= (-prior["fragment_margin"], prior["structure_model"]):
                    continue
                if calculator is None:
                    calculator = CysHbondCalculator(model)
                selected[position] = dict(
                    site_id=f"{protein_id}_C{position}", structure_model=name,
                    structure_sha256=hashlib.sha256(compressed).hexdigest(),
                    fragment_margin=margin, hbond_status="computed", hbond_method=METHOD,
                    **calculator.calculate(residues[position - start - 1]))
    missing = set(positions) - selected.keys()
    if missing:
        raise ValueError(f"No AlphaFold fragment covers Cys positions: {sorted(missing)}")
    return pd.DataFrame([selected[p] for p in positions])


def merge_hbond_features(table, hbond):
    """Attach descriptors only when the exact structure source matches."""
    if not table.site_id.is_unique or not hbond.site_id.is_unique:
        raise ValueError("Duplicate site IDs")
    columns = ["site_id", "structure_model", "structure_sha256", "hbond_status", "hbond_method", *FEATURES]
    base = table.drop(columns=["hbond_status", "hbond_method", *FEATURES], errors="ignore")
    result = base.merge(hbond[columns], on=["site_id", "structure_model", "structure_sha256"],
                        how="left", validate="one_to_one", sort=False)
    if not result.site_id.equals(table.site_id) or result.hbond_status.isna().any():
        raise ValueError("Hydrogen-bond features do not match the current structure table")
    return result


def build_all(archive=ARCHIVE):
    """Compute all mapped experimental sites and update the shared feature tables."""
    structure = pd.read_csv(OUT / "cys_structure_features.tsv", sep="\t")
    combined = pd.read_parquet(OUT / "cys_features.parquet")
    sites = pd.read_parquet(OUT / "cys_sequence_features.parquet",
                            columns=["site_id", "sequence_id", "cys_position", "sequence_sha256"])
    reference = pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t",
                            usecols=["sequence_id", "sequence", "sequence_sha256"]).set_index("sequence_id")
    if not sites.sequence_id.map(reference.sequence_sha256).equals(sites.sequence_sha256):
        raise ValueError("Reference sequence checksums do not match the site table")
    if not structure.site_id.equals(sites.site_id) or not combined.site_id.equals(sites.site_id):
        raise ValueError("Input tables have different site order")
    mapped = structure.loc[structure.structure_status.eq("mapped")].merge(sites, on="site_id", validate="one_to_one")
    groups = {name: rows for name, rows in mapped.groupby("structure_model")}
    records = []
    with tarfile.open(archive, "r:") as source:
        for member in source:
            name = member.name.removesuffix(".pdb.gz")
            if name not in groups:
                continue
            rows = groups.pop(name)
            compressed = source.extractfile(member).read()
            digest = hashlib.sha256(compressed).hexdigest()
            if not rows.structure_sha256.eq(digest).all() or rows.sequence_id.nunique() != 1:
                raise ValueError(f"Structure provenance mismatch: {name}")
            model, residues, start = _mapped_model(compressed, name, reference.loc[rows.sequence_id.iloc[0], "sequence"])
            calculator = CysHbondCalculator(model)
            for row in rows.itertuples():
                index = row.cys_position - start - 1
                if not 0 <= index < len(residues):
                    raise ValueError(f"Position outside selected fragment: {row.site_id}")
                records.append(dict(site_id=row.site_id, **calculator.calculate(residues[index])))
            if len(records) % 500 < len(rows):
                print(f"Computed {len(records)}/{len(mapped)} sites", flush=True)
    if groups or len(records) != len(mapped):
        raise ValueError(f"Missing structure models: {list(groups)}")
    result = structure[["site_id", "structure_model", "structure_sha256", "structure_status"]].merge(
        pd.DataFrame(records), on="site_id", how="left", validate="one_to_one", sort=False)
    result["hbond_status"] = result.structure_status.where(result.structure_status.ne("mapped"), "computed")
    result["hbond_method"] = METHOD
    result = result.drop(columns="structure_status")
    for col in FEATURES:
        if col.startswith("hbond_n_"):
            result[col] = result[col].astype("Int64")
    updated_structure = merge_hbond_features(structure, result)
    updated_combined = merge_hbond_features(combined, result)
    old_columns = [c for c in combined if c not in FEATURES and c not in {"hbond_status", "hbond_method"}]
    pd.testing.assert_frame_equal(combined[old_columns], updated_combined[old_columns])
    artifacts = ((result, OUT / "cys_hbond_features.tsv"),
                 (updated_structure, OUT / "cys_structure_features.tsv"),
                 (updated_combined, OUT / "cys_features.parquet"))
    # 全部文件写入并验证后再发布，计算失败时保留原来的总表。
    for frame, path in artifacts:
        staged = path.with_suffix(path.suffix + ".part")
        if path.suffix == ".parquet":
            frame.to_parquet(staged, index=False, compression="zstd")
            pd.testing.assert_frame_equal(frame, pd.read_parquet(staged))
        else:
            frame.to_csv(staged, sep="\t", index=False, na_rep="NA")
    for _, path in artifacts:
        path.with_suffix(path.suffix + ".part").replace(path)
    summary = dict(method=METHOD, biopython=Bio.__version__, site_count=len(result),
                   status_counts=result.hbond_status.value_counts().to_dict(),
                   feature_columns=FEATURES, radii_angstrom=RADII,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / "hbond_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="Potential donor/acceptor environments around cysteine SG")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--protein", help="UniProt accession in the local reference")
    modes.add_argument("--pdb", type=Path, help="A single-model PDB or PDB.gz file")
    modes.add_argument("--all", action="store_true", help="Update all experimental site feature tables")
    parser.add_argument("--positions", type=int, nargs="+", help="1-based reference positions or PDB residue numbers")
    parser.add_argument("--chain", default="A")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, help="CSV output for protein or PDB mode")
    args = parser.parse_args()
    if args.all:
        if args.positions or args.output:
            parser.error("--all cannot be combined with --positions or --output")
        build_all(args.archive)
    else:
        if not args.positions:
            parser.error("--positions is required")
        if args.protein:
            frame = get_cys_hbond_features(args.protein, args.positions, args.archive)
        else:
            frame = pd.DataFrame([dict(residue_number=p, chain_id=args.chain,
                                      **calculate_cys_hbond_features(args.pdb, p, args.chain))
                                  for p in args.positions])
        if args.output:
            frame.to_csv(args.output, index=False, na_rep="NA")
        else:
            print(frame.to_csv(index=False, na_rep="NA"), end="")


if __name__ == "__main__":
    main()
