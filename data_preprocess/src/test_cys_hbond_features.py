import gzip
import io
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist

from cys_hbond_features import (
    ARCHIVE, ROOT, RADII, ROLES, CysHbondCalculator,
    calculate_cys_hbond_features, get_cys_hbond_features, merge_hbond_features,
)


class CysHbondTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tarfile.open(ARCHIVE, "r:") as archive:
            cls.compressed = archive.extractfile("AF-P04637-F1-model_v6.pdb.gz").read()
        cls.model = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(
            "P04637", io.StringIO(gzip.decompress(cls.compressed).decode("ascii")))[0]
        cls.calculator = CysHbondCalculator(cls.model)
        scratch = TemporaryDirectory(dir=ROOT / ".environment_check")
        cls.addClassCleanup(scratch.cleanup)
        cls.path = Path(scratch.name) / "hbond_test_P04637.pdb.gz"
        cls.path.write_bytes(cls.compressed)

    def test_real_atom_chemistry(self):
        checks = {("LYS", "NZ"): ["donor_sidechain"],
                  ("ASN", "OD1"): ["acceptor_sidechain"],
                  ("ASN", "ND2"): ["donor_sidechain"],
                  ("PRO", "N"): [], ("TRP", "NE1"): ["donor_sidechain"],
                  ("HIS", "ND1"): ["donor_sidechain", "acceptor_sidechain"]}
        seen = set()
        for atom in self.calculator.atoms:
            key = (atom.parent.resname, atom.name)
            if key in checks:
                self.assertEqual(self.calculator.atom_roles(atom), checks[key])
                seen.add(key)
        self.assertEqual(seen, checks.keys())

    def test_real_coordinates_against_brute_force(self):
        for residue in self.model["A"]:
            if residue.resname != "CYS":
                continue
            result = self.calculator.calculate(residue)
            atoms = [a for a in self.calculator.atoms if a.parent != residue]
            distances = cdist([residue["SG"].coord], [a.coord for a in atoms])[0]
            for label, radius in RADII.items():
                expected = [a for a, distance in zip(atoms, distances) if distance <= radius]
                self.assertEqual(result[f"hbond_n_heavy_{label}"], len(expected))
                for role in ROLES:
                    count = sum(role in self.calculator.atom_roles(a) for a in expected)
                    self.assertEqual(result[f"hbond_n_{role}_{label}"], count)
                    self.assertAlmostEqual(result[f"hbond_fraction_{role}_{label}"], count / len(expected))
            for role in ROLES:
                self.assertLessEqual(result[f"hbond_n_{role}_5a"], result[f"hbond_n_{role}_7p5a"])

    def test_reference_mapping_and_local_pdb_agree(self):
        frame = get_cys_hbond_features("P04637", [176, 238])
        for row in frame.to_dict("records"):
            position = int(row["site_id"].split("_C")[1])
            local = calculate_cys_hbond_features(self.path, position)
            for key, value in local.items():
                self.assertEqual(row[key], value)

    def test_invalid_sites_fail(self):
        with self.assertRaises(ValueError):
            calculate_cys_hbond_features(self.path, 1)
        with self.assertRaises(ValueError):
            get_cys_hbond_features("P04637", [1])
        with self.assertRaises(ValueError):
            get_cys_hbond_features("P04637", [176, 176])

    def test_provenance_mismatch_fails(self):
        frame = get_cys_hbond_features("P04637", [176])
        base = frame[["site_id", "structure_model", "structure_sha256"]].copy()
        pd.testing.assert_frame_equal(merge_hbond_features(base, frame),
                                      frame.drop(columns="fragment_margin"), check_like=True)
        base.loc[0, "structure_sha256"] = "invalid"
        with self.assertRaises(ValueError):
            merge_hbond_features(base, frame)


if __name__ == "__main__":
    unittest.main()
