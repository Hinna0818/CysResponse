import gzip
import hashlib
import io

import biotite.structure as structure
import numpy as np
from Bio.SeqUtils import seq1
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree


HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
AROMATIC_RES = {"PHE", "TYR", "TRP"}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
CAP_DIST = 15.0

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
        res_sets = {}
        other_heavy_counts = {}
        for r in (6, 8, 10):
            nbr_atoms = np.array(tree.query_ball_point(sulfur, r), dtype=int)
            others = nbr_atoms[res_index[nbr_atoms] != idx]
            other_heavy_counts[r] = len(others)
            uniq_res = np.unique(res_index[others]) if len(others) else np.array([], dtype=int)
            res_sets[r] = [str(res_names[ri]) for ri in uniq_res]

        def frac_in(r: int, allowed: set[str]) -> float:
            names = res_sets[r]
            return float(sum(rn in allowed for rn in names) / len(names)) if names else 0.0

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
            pocket_hydrophobic_frac_8a=frac_in(8, HYDROPHOBIC_RES),
            pocket_aromatic_frac_8a=frac_in(8, AROMATIC_RES),
            min_dist_pos_n_15a=d_pos,
            min_dist_acid_o_15a=d_acid,
            min_dist_aromatic_15a=d_arom,
            min_dist_other_sg_15a=d_other_sg,
            chi1_sin=chi1_sin,
            chi1_cos=chi1_cos,
            sg_cb_outward_cos_10a=sg_cb_outward,
            sg_burial_shell_ratio=float(other_heavy_counts[10] / (other_heavy_counts[6] + 1.0)),
        )
        results.append(row)
    return results
