import gzip
import io
import numpy as np
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import NeighborSearch, PDBParser
from Bio.SeqUtils import seq1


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
        sulfurs = [a for a in self.atoms if a.name == "SG" and a.parent.resname == "CYS"]
        self.disulfide_sulfurs = set()
        if sulfurs:
            for left, right in NeighborSearch(sulfurs).search_all(2.5):
                if left.parent != right.parent:
                    self.disulfide_sulfurs.update((left, right))

    def calculate(self, residue):
        # Count potential side-chain donors and acceptors, excluding bonded sulfur.
        atoms = [a for a in self.neighbors.search(residue["SG"].coord, 5.0)
                 if a.parent != residue and a not in self.disulfide_sulfurs]
        return {
            f"hbond_n_{role}_sidechain_5a": sum(a.name in rules.get(a.parent.resname, ())
                                               for a in atoms)
            for role, rules in (("donor", DONORS), ("acceptor", ACCEPTORS))
        }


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
