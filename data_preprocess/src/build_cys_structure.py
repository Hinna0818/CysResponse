import gzip
import hashlib
import io
import re

import freesasa
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from propka.run import single

ARCHIVE_BYTES = 5177506304
FIELDS = ["structure_model", "structure_sha256", "fragment_margin", "structure_status",
          "af_plddt", "sidechain_rsasa", "cys_pka", "pka_status"]


def compute_model(task):
    model, compressed, sequence, targets = task
    digest = hashlib.sha256(compressed).hexdigest()
    pdb = gzip.decompress(compressed).decode("ascii")
    structure = PDBParser(QUIET=True).get_structure(model, io.StringIO(pdb))
    chain, = structure.get_chains()
    residues = list(chain)
    observed = "".join(seq1(r.resname, custom_map={"SEC": "U", "PYL": "O"}) for r in residues)
    start = sequence.find(observed)
    result = []
    if start < 0 or sequence.find(observed, start + 1) != -1:
        result = [dict(site_id=site, structure_model=model, structure_sha256=digest,
                       structure_status="sequence_mismatch_or_ambiguous", fragment_margin=-1)
                  for site, _ in targets]
    represented = [(site, pos, residues[pos - start - 1]) for site, pos in targets
                   if start < pos <= start + len(residues)] if not result else []
    if represented:
        fs = freesasa.structureFromBioPDB(structure)
        surface = freesasa.calc(fs, freesasa.Parameters({"probe-radius": 1.4, "n-threads": 1}))
        areas = surface.residueAreas()[chain.id]
        mol = single("model.pdb", stream=io.StringIO(pdb), write_pka=False)
        conf, = mol.conformation_names
        groups = {g.atom.res_num: g for g in mol.conformations[conf].groups if g.type == "CYS"}
        for site, pos, res in represented:
            if res.resname != "CYS":
                raise ValueError(f"Expected cysteine at {site}")
            row = dict(site_id=site, structure_model=model, structure_sha256=digest,
                       fragment_margin=min(pos - start - 1, start + len(residues) - pos))
            number = res.id[1]
            if "SG" not in res:
                result.append(dict(row, structure_status="missing_sg"))
                continue
            row.update(structure_status="mapped", af_plddt=float(res["CA"].bfactor),
                       sidechain_rsasa=round(areas[str(number)].relativeSideChain, 8))
            group = groups.get(number)
            if group is not None and group.titratable and not group.atom.cysteine_bridge:
                if not np.isfinite(group.pka_value):
                    raise ValueError(f"Invalid PROPKA value at {site}")
                row.update(cys_pka=float(group.pka_value), pka_status="estimated")
            else:
                bridge = any(other != res and "SG" in other and other["SG"] - res["SG"] <= 2.5
                             for other in residues)
                row["pka_status"] = "disulfide_geometry" if bridge else "not_titratable_in_model"
            result.append(row)
    return result


def annotate_entries(sites, entries):
    checksums = sites.set_index("sequence_id").sequence_sha256.to_dict()
    covered, annotations = set(), {}
    ion = re.compile(r"(?:Zn|Fe|Cu|Co|Ca|Mg|Mn|Ni|Mo|Na|K)(?:\(\d?\+\)| cation)?")
    for entry in entries:
        name = entry["primaryAccession"]
        if name not in checksums:
            continue
        sequence = entry["sequence"]["value"]
        if hashlib.sha256(sequence.encode()).hexdigest() != checksums[name]:
            continue
        covered.add(name)
        for feature in entry.get("features", []):
            loc = feature["location"]
            begin, end = loc["start"], loc["end"]
            if feature["type"] == "Disulfide bond":
                positions = [p["value"] for p in (begin, end) if p.get("modifier") == "EXACT"]
                label = "disulfide"
            elif feature["type"] == "Binding site" and begin == end and begin.get("modifier") == "EXACT":
                ligand = feature["ligand"]["name"]
                part = feature.get("ligandPart", {}).get("name", "")
                if not (ion.fullmatch(part) or ion.fullmatch(ligand) or "metal cation" in ligand
                        or re.fullmatch(r"\[\dFe-\dS\] cluster", ligand)):
                    continue
                positions = [begin["value"]]
                label = "metal:" + ligand
            else:
                continue
            for pos in positions:
                if sequence[pos - 1] == "C":
                    annotations.setdefault(f"{name}_C{pos}", set()).add(label)
    labels = sites.site_id.map({site: "|".join(sorted(values)) for site, values in annotations.items()})
    return labels.where(labels.notna(), sites.sequence_id.map(
        lambda name: "none_annotated" if name in covered else "annotation_unavailable"))


def select_structures(sites, records):
    columns = ["site_id", *FIELDS]
    table = pd.DataFrame.from_records(records, columns=columns)
    table["mapped"] = table.structure_status.eq("mapped")
    table = table.sort_values(["mapped", "fragment_margin", "structure_model"],
                              ascending=[False, False, True]).drop_duplicates("site_id")
    table = sites[["site_id"]].merge(table[columns], how="left", validate="one_to_one")
    table["structure_status"] = table.structure_status.fillna(
        "no_matching_af_model_or_fragment")
    table["pka_status"] = table.pka_status.fillna(table.structure_status)
    table["uniprot_thiol_annotation"] = sites["uniprot_thiol_annotation"].to_numpy()
    masked = (table.structure_status.eq("mapped") &
              ~table.uniprot_thiol_annotation.isin(["none_annotated", "annotation_unavailable"]))
    table.loc[masked, "cys_pka"] = np.nan
    table.loc[masked, "pka_status"] = "annotated_disulfide_or_metal"
    return table
