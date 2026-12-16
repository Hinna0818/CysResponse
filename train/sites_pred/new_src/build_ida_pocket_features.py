import argparse
import gzip
import hashlib
import io
import os
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import biotite.structure as structure
import numpy as np
import pandas as pd
from Bio.SeqUtils import seq1
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "train/sites_pred/data"
STRUCTURE_TABLE = ROOT / "data_preprocess/cys_embedding/cys_structure_features.tsv"
ARCHIVE = ROOT / ".environment_check/UP000005640_9606_HUMAN_v6.tar"

HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
AROMATIC_RES = {"PHE", "TYR", "TRP"}
POLAR_RES = {"SER", "THR", "ASN", "GLN", "TYR"}
POS_RES = {"ARG", "LYS"}
NEG_RES = {"ASP", "GLU"}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
CAP_DIST = 15.0

POCKET_COLUMNS = [
    "pocket_res_count_6a",
    "pocket_res_count_8a",
    "pocket_res_count_10a",
    "pocket_hydrophobic_frac_6a",
    "pocket_hydrophobic_frac_8a",
    "pocket_hydrophobic_frac_10a",
    "pocket_aromatic_count_8a",
    "pocket_aromatic_frac_8a",
    "pocket_polar_frac_8a",
    "pocket_charged_pos_count_8a",
    "pocket_charged_neg_count_8a",
    "pocket_net_charge_6a",
    "pocket_net_charge_8a",
    "min_dist_arg_n_15a",
    "min_dist_lys_nz_15a",
    "min_dist_his_n_15a",
    "min_dist_pos_n_15a",
    "min_dist_acid_o_15a",
    "electrostatic_dist_diff_15a",
    "min_dist_aromatic_15a",
    "min_dist_other_sg_15a",
    "chi1_sin",
    "chi1_cos",
    "sg_cb_outward_cos_10a",
    "sg_burial_shell_ratio",
]


def read_inputs(site_tables: list[Path], structure_table: Path):
    sites = pd.concat(
        [pd.read_csv(path, sep="\t", usecols=["site_id", "sequence_id"]) for path in site_tables],
        ignore_index=True,
    )
    if sites.site_id.duplicated().any():
        raise ValueError("Duplicate site_id across site tables")

    struct_cols = ["site_id", "structure_model", "structure_sha256", "structure_status", "af_plddt"]
    table = pd.read_csv(structure_table, sep="\t", usecols=struct_cols)
    sites = sites.merge(table, on="site_id", how="left", validate="one_to_one")
    if sites["structure_status"].isna().any():
        raise ValueError("Missing structure_status for IDA sites")

    sites["position"] = sites.site_id.str.rsplit("_C", n=1).str[-1].astype(int)
    if not sites.site_id.eq(sites.sequence_id + "_C" + sites.position.astype(str)).all():
        raise ValueError("Site ID does not match sequence_id + position")

    sequences = (
        pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t", usecols=["sequence_id", "sequence"])
        .set_index("sequence_id")
        .sequence
    )
    return sites, sequences


def iter_structure_jobs(archive: tarfile.TarFile, sites: pd.DataFrame, sequences: pd.Series):
    mapped = sites[sites.structure_status.eq("mapped")]
    targets = {f"{model}.pdb.gz": group for model, group in mapped.groupby("structure_model")}
    for member in archive:
        if member.name not in targets:
            continue
        group = targets.pop(member.name)
        (accession,) = group.sequence_id.unique()
        (digest,) = group.structure_sha256.unique()
        rows = list(group[["site_id", "position", "af_plddt"]].itertuples(index=False, name=None))
        yield archive.extractfile(member).read(), digest, sequences.at[accession], rows
        if not targets:
            break
    if targets:
        raise ValueError(f"Archive missing {len(targets)} mapped AlphaFold structures")


def min_distance_to_mask(sulfur: np.ndarray, coords: np.ndarray, mask: np.ndarray, cap: float = CAP_DIST) -> float:
    if not np.any(mask):
        return cap
    dists = np.linalg.norm(coords[mask] - sulfur, axis=1)
    return float(min(float(dists.min()), cap))


def compute_structure_pocket(job):
    compressed, digest, reference, targets = job
    if hashlib.sha256(compressed).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {targets[0][0]}")

    pdb = PDBFile.read(io.StringIO(gzip.decompress(compressed).decode("ascii")))
    atoms = pdb.get_structure(model=1, extra_fields=["b_factor"])
    atoms = atoms[~np.isin(atoms.element, ["H", "D"])]
    starts = structure.get_residue_starts(atoms)
    res_index = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(atoms))))
    res_names = atoms.res_name[starts]
    observed = seq1("".join(res_names), custom_map={"SEC": "U", "PYL": "O"})
    offset = reference.find(observed)
    if offset < 0 or reference.find(observed, offset + 1) >= 0:
        raise ValueError(f"Unique sequence alignment failed for {targets[0][0]}")

    ca = atoms[atoms.atom_name == "CA"]
    if len(ca) != len(starts) or not np.array_equal(ca.res_id, atoms.res_id[starts]):
        raise ValueError(f"Missing ordered CA atoms for {targets[0][0]}")

    coords = atoms.coord.astype(float)
    atom_names = atoms.atom_name
    atom_res_names = atoms.res_name
    tree = cKDTree(coords)

    # Precompute functional atom masks once per structure
    is_arg_n = (atom_res_names == "ARG") & np.isin(atom_names, ["NE", "NH1", "NH2"])
    is_lys_nz = (atom_res_names == "LYS") & (atom_names == "NZ")
    is_his_n = (atom_res_names == "HIS") & np.isin(atom_names, ["ND1", "NE2"])
    is_acid_o = (
        ((atom_res_names == "ASP") & np.isin(atom_names, ["OD1", "OD2"]))
        | ((atom_res_names == "GLU") & np.isin(atom_names, ["OE1", "OE2"]))
    )
    is_arom_sc = np.isin(atom_res_names, list(AROMATIC_RES)) & (~np.isin(atom_names, list(BACKBONE_ATOMS)))
    is_cys_sg = (atom_res_names == "CYS") & (atom_names == "SG")

    results = []
    for site, position, expected_plddt in targets:
        idx = position - offset - 1
        if not 0 <= idx < len(starts) or observed[idx] != "C":
            raise ValueError(f"Failed Cys mapping for {site}")
        if not np.isclose(ca.b_factor[idx], expected_plddt, atol=0.005):
            raise ValueError(f"pLDDT mismatch for {site}")

        self_mask = res_index == idx
        sg_matches = coords[self_mask & (atom_names == "SG")]
        if len(sg_matches) != 1:
            raise ValueError(f"Expected 1 SG atom for {site}, found {len(sg_matches)}")
        sulfur = sg_matches[0]

        # Dihedral chi1 (N - CA - CB - SG) and CB->SG bond vector
        n_c = coords[self_mask & (atom_names == "N")]
        ca_c = coords[self_mask & (atom_names == "CA")]
        cb_c = coords[self_mask & (atom_names == "CB")]
        if len(n_c) == 1 and len(ca_c) == 1 and len(cb_c) == 1:
            chi1 = float(structure.dihedral(n_c[0], ca_c[0], cb_c[0], sulfur))
            chi1_sin = float(np.sin(chi1))
            chi1_cos = float(np.cos(chi1))
            cb_sg = sulfur - cb_c[0]
            cb_sg_norm = float(np.linalg.norm(cb_sg))
        else:
            chi1_sin, chi1_cos = np.nan, np.nan
            cb_sg, cb_sg_norm = None, 0.0

        # Neighborhood shells around SG (excluding self residue)
        shell_counts = {}
        res_sets = {}
        other_heavy_counts = {}
        for r in (6, 8, 10):
            nbr_atoms = np.array(tree.query_ball_point(sulfur, r), dtype=int)
            others = nbr_atoms[res_index[nbr_atoms] != idx]
            other_heavy_counts[r] = len(others)
            uniq_res = np.unique(res_index[others]) if len(others) else np.array([], dtype=int)
            res_sets[r] = [str(res_names[ri]) for ri in uniq_res]
            shell_counts[r] = len(uniq_res)

        def frac_in(r: int, allowed: set[str]) -> float:
            names = res_sets[r]
            return float(sum(rn in allowed for rn in names) / len(names)) if names else 0.0

        def count_in(r: int, allowed: set[str]) -> int:
            return int(sum(rn in allowed for rn in res_sets[r]))

        # Outward sidechain orientation relative to 10A heavy-atom local centroid
        nbr10 = np.array(tree.query_ball_point(sulfur, 10.0), dtype=int)
        others10 = nbr10[res_index[nbr10] != idx]
        if cb_sg is not None and cb_sg_norm > 1e-6 and len(others10) > 0:
            centroid = coords[others10].mean(axis=0)
            from_center = sulfur - centroid
            fc_norm = float(np.linalg.norm(from_center))
            if fc_norm > 1e-6:
                sg_cb_outward = float(np.dot(cb_sg / cb_sg_norm, from_center / fc_norm))
            else:
                sg_cb_outward = 0.0
        else:
            sg_cb_outward = 1.0

        # Minimum distances to functional groups (excluding self residue)
        not_self = ~self_mask
        d_arg = min_distance_to_mask(sulfur, coords, is_arg_n & not_self)
        d_lys = min_distance_to_mask(sulfur, coords, is_lys_nz & not_self)
        d_his = min_distance_to_mask(sulfur, coords, is_his_n & not_self)
        d_pos = min(d_arg, d_lys, d_his)
        d_acid = min_distance_to_mask(sulfur, coords, is_acid_o & not_self)
        d_arom = min_distance_to_mask(sulfur, coords, is_arom_sc & not_self)
        d_other_sg = min_distance_to_mask(sulfur, coords, is_cys_sg & not_self)

        row = dict(
            site_id=site,
            sg_other_heavy_count_6a=other_heavy_counts[6],
            pocket_res_count_6a=shell_counts[6],
            pocket_res_count_8a=shell_counts[8],
            pocket_res_count_10a=shell_counts[10],
            pocket_hydrophobic_frac_6a=frac_in(6, HYDROPHOBIC_RES),
            pocket_hydrophobic_frac_8a=frac_in(8, HYDROPHOBIC_RES),
            pocket_hydrophobic_frac_10a=frac_in(10, HYDROPHOBIC_RES),
            pocket_aromatic_count_8a=count_in(8, AROMATIC_RES),
            pocket_aromatic_frac_8a=frac_in(8, AROMATIC_RES),
            pocket_polar_frac_8a=frac_in(8, POLAR_RES),
            pocket_charged_pos_count_8a=count_in(8, POS_RES),
            pocket_charged_neg_count_8a=count_in(8, NEG_RES),
            pocket_net_charge_6a=count_in(6, POS_RES) - count_in(6, NEG_RES),
            pocket_net_charge_8a=count_in(8, POS_RES) - count_in(8, NEG_RES),
            min_dist_arg_n_15a=d_arg,
            min_dist_lys_nz_15a=d_lys,
            min_dist_his_n_15a=d_his,
            min_dist_pos_n_15a=d_pos,
            min_dist_acid_o_15a=d_acid,
            electrostatic_dist_diff_15a=d_acid - d_pos,
            min_dist_aromatic_15a=d_arom,
            min_dist_other_sg_15a=d_other_sg,
            chi1_sin=chi1_sin,
            chi1_cos=chi1_cos,
            sg_cb_outward_cos_10a=sg_cb_outward,
            sg_burial_shell_ratio=float(other_heavy_counts[10] / (other_heavy_counts[6] + 1.0)),
        )
        results.append(row)
    return results


def main():
    from itertools import batched

    parser = argparse.ArgumentParser(description="Compute lightweight 3D pocket features for IDA Cys sites.")
    parser.add_argument(
        "--site-tables",
        nargs="+",
        type=Path,
        default=[DATA / "training_data/IDA_train.tsv", DATA / "test_data/IDA_test.tsv"],
    )
    parser.add_argument("--structure-table", type=Path, default=STRUCTURE_TABLE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DATA / "ida_pocket/pocket_features.tsv")
    args = parser.parse_args()

    sites, sequences = read_inputs(args.site_tables, args.structure_table)
    rows_out = []
    with tarfile.open(args.archive, "r:") as archive, ProcessPoolExecutor(args.workers) as pool:
        for idx, batch in enumerate(batched(iter_structure_jobs(archive, sites, sequences), 96), 1):
            for rows in pool.map(compute_structure_pocket, batch):
                rows_out.extend(rows)
            if idx % 10 == 0:
                print(f"Processed {len(rows_out)} mapped sites...", flush=True)

    mapped_count = int(sites.structure_status.eq("mapped").sum())
    if len(rows_out) != mapped_count:
        raise ValueError(f"Expected {mapped_count} mapped rows, got {len(rows_out)}")

    pocket_df = pd.DataFrame(rows_out, columns=["site_id", *POCKET_COLUMNS])
    result = sites[["site_id"]].merge(pocket_df, on="site_id", how="left", validate="one_to_one")
    if result.isin([np.inf, -np.inf]).any().any():
        raise ValueError("Infinite values found in pocket features")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".tsv.part", dir=args.output.parent, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        result.to_csv(tmp_path, sep="\t", index=False, na_rep="NA", float_format="%.6g")
        os.replace(tmp_path, args.output)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    print(f"Saved {len(result)} rows ({mapped_count} mapped) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
