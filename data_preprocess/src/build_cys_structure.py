import argparse
import gzip
import hashlib
import io
import json
import logging
import re
import tarfile
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import freesasa
import numpy as np
import pandas as pd
from Bio.PDB import NeighborSearch, PDBParser
from Bio.SeqUtils import seq1
from propka.run import single

if __package__:
    from .cys_hbond_features import merge_hbond_features
else:
    from cys_hbond_features import merge_hbond_features


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".environment_check"
OUT = ROOT / "data_preprocess/cys_embedding"
ARCHIVE_BYTES = 5177506304
TYPES = ("ASP", "GLU", "LYS", "ARG", "HIS")
COUNTS = [f"n_{aa.lower()}_12a" for aa in TYPES]
FIELDS = ["structure_model", "structure_sha256", "fragment_margin", "structure_status",
          "af_plddt", "sg_sasa_a2", "sidechain_rsasa", *COUNTS, "cys_pka", "pka_status"]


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
        atoms = [a for a in chain.get_atoms() if a.element != "H"]
        neighbors = NeighborSearch(atoms)
        fs = freesasa.structureFromBioPDB(structure)
        surface = freesasa.calc(fs, freesasa.Parameters({"probe-radius": 1.4, "n-threads": 1}))
        areas = surface.residueAreas()[chain.id]
        sulfur = {int(fs.residueNumber(i)): surface.atomArea(i) for i in range(fs.nAtoms())
                  if fs.atomName(i).strip() == "SG" and fs.residueName(i).strip() == "CYS"}
        mol = single("model.pdb", stream=io.StringIO(pdb), write_pka=False)
        conf, = mol.conformation_names
        groups = {g.atom.res_num: g for g in mol.conformations[conf].groups if g.type == "CYS"}
        for site, pos, res in represented:
            if res.resname != "CYS":
                raise ValueError(f"目标残基不是 Cys：{site}")
            row = dict(site_id=site, structure_model=model, structure_sha256=digest,
                       fragment_margin=min(pos - start - 1, start + len(residues) - pos))
            number = res.id[1]
            if "SG" not in res:
                result.append(dict(row, structure_status="missing_sg", pka_status="missing_sg"))
                continue
            counts = Counter(r.resname for r in neighbors.search(res["SG"].coord, 12.0, "R") if r != res)
            row.update(zip(COUNTS, (counts[t] for t in TYPES)))
            row.update(structure_status="mapped", af_plddt=float(res["CA"].bfactor),
                       sg_sasa_a2=round(sulfur[number], 6),
                       sidechain_rsasa=round(areas[str(number)].relativeSideChain, 8))
            group = groups.get(number)
            if group is not None and group.titratable and not group.atom.cysteine_bridge:
                if not np.isfinite(group.pka_value):
                    raise ValueError(f"PROPKA 返回无效数值：{site}")
                row.update(cys_pka=float(group.pka_value), pka_status="estimated")
            else:
                status = "disulfide_geometry" if any(
                    a.name == "SG" and a.parent != res for a in neighbors.search(res["SG"].coord, 2.5)
                ) else "not_titratable_in_model"
                row["pka_status"] = status
            result.append(row)
    return result


def compute(task):
    model, compressed, sequence, targets = task
    digest = hashlib.sha256(compressed).hexdigest()
    key = hashlib.sha256(repr((digest, sequence, targets)).encode()).hexdigest()
    cached = CACHE / "cys_structure_v1" / f"{model}-{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    logging.getLogger("propka").setLevel(logging.ERROR)
    result = compute_model(task)
    staged = cached.with_suffix(".part")
    staged.write_text(json.dumps(result, allow_nan=False))
    staged.replace(cached)
    return result


def read_models(path, targets, sequences, partial):
    # 下载过程中只处理已经完整写入的 tar 成员；最终按官方文件大小确认归档完整。
    with tarfile.open(path, "r:") as archive:
        while True:
            offset = archive.offset if not archive.firstmember else 0
            while path.stat().st_size < offset + 512:
                if partial:
                    return
                time.sleep(2)
            member = archive.next()
            if member is None:
                if path.stat().st_size != ARCHIVE_BYTES:
                    raise ValueError("结构归档不完整")
                return
            match = re.fullmatch(r"(AF-(.+)-F\d+-model_v6)\.pdb\.gz", member.name)
            if not match or match[2] not in targets:
                continue
            while path.stat().st_size < member.offset_data + member.size:
                if partial:
                    return
                time.sleep(2)
            protein = match[2]
            yield match[1], archive.extractfile(member).read(), sequences[protein], targets[protein]


def annotate_thiols(sites):
    source = CACHE / "human_binding_disulfide.json.gz"
    with gzip.open(source, "rt") as handle:
        entries = json.load(handle)["results"]
    return annotate_entries(sites, entries)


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
            # 只保留精确的二硫键端点或明确指定单个残基的配位注释。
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


def select_structures(sites, records, done=True):
    columns = ["site_id", *FIELDS]
    table = pd.DataFrame.from_records(records, columns=columns)
    # 重叠片段优先采用有 SG 且目标离片段边界最远的结构。
    table["mapped"] = table.structure_status.eq("mapped")
    table = table.sort_values(["mapped", "fragment_margin", "structure_model"],
                              ascending=[False, False, True]).drop_duplicates("site_id")
    table = sites[["site_id"]].merge(table[columns], how="left", validate="one_to_one")
    table["structure_status"] = table.structure_status.fillna(
        "no_matching_af_model_or_fragment" if done else "pending_structure")
    table["pka_status"] = table.pka_status.fillna(table.structure_status)
    table["uniprot_thiol_annotation"] = sites["uniprot_thiol_annotation"].to_numpy()
    masked = (table.structure_status.eq("mapped") &
              ~table.uniprot_thiol_annotation.isin(["none_annotated", "annotation_unavailable"]))
    table.loc[masked, "cys_pka"] = np.nan
    table.loc[masked, "pka_status"] = "annotated_disulfide_or_metal"
    for k in COUNTS:
        table[k] = table[k].astype("Int64")
    mapped = table.structure_status.eq("mapped")
    if (table.loc[mapped, ["af_plddt", "sg_sasa_a2", "sidechain_rsasa", *COUNTS]].isna().any().any()
            or not table.cys_pka.notna().equals(table.pka_status.eq("estimated"))):
        raise ValueError("结构结果与状态不一致")
    return table


def publish(sites, records, done):
    table = select_structures(sites, records, done)
    mapped = table.structure_status.eq("mapped")
    hbond_path = OUT / "cys_hbond_features.tsv"
    if hbond_path.exists():
        table = merge_hbond_features(table, pd.read_csv(hbond_path, sep="\t"))
    path = OUT / "cys_structure_features.tsv"
    staged = path.with_suffix(".tsv.part")
    table.to_csv(staged, sep="\t", index=False, na_rep="NA")
    staged.replace(path)
    # 输出可直接连接实验标签的总表，按相同的位点顺序保留 320 个独立的 float32 列。
    sequence = pd.read_parquet(OUT / "cys_sequence_features.parquet")
    if not sequence.site_id.equals(table.site_id):
        raise ValueError("序列表与结构表的位点或顺序不一致")
    combined = pd.concat([sequence, table.drop(columns="site_id")], axis=1)
    target = OUT / "cys_features.parquet"
    staged = target.with_suffix(".parquet.part")
    combined.to_parquet(staged, index=False, compression="zstd")
    staged.replace(target)
    print(f"已映射 {mapped.sum()}/{len(table)}，pKa {table.cys_pka.count()}，归档处理完成 {done}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--available-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    sites = pd.read_parquet(OUT / "cys_sequence_features.parquet",
                            columns=["site_id", "sequence_id", "cys_position", "sequence_sha256"])
    sites["uniprot_thiol_annotation"] = annotate_thiols(sites)
    ref = pd.read_csv(ROOT / "uniprot_data/protein_sequences.tsv", sep="\t",
                      usecols=["sequence_id", "sequence", "sequence_sha256"]).set_index("sequence_id")
    if not sites.sequence_id.map(ref.sequence_sha256).equals(sites.sequence_sha256):
        raise ValueError("参考序列版本与 embedding 不符")
    targets = {name: list(g[["site_id", "cys_position"]].itertuples(index=False, name=None))
               for name, g in sites.groupby("sequence_id")}
    (CACHE / "cys_structure_v1").mkdir(exist_ok=True)
    prior_sites = set()
    previous = OUT / "cys_structure_features.tsv"
    if previous.exists():
        prior = pd.read_csv(previous, sep="\t", usecols=["site_id", "structure_status"])
        prior_sites = set(prior.loc[prior.structure_status.eq("mapped"), "site_id"])
    records, pending = [], set()
    last = time.monotonic()
    with ProcessPoolExecutor(args.workers) as workers:
        for task in read_models(args.archive, targets, ref.sequence, args.available_only):
            pending.add(workers.submit(compute, task))
            if len(pending) >= 2 * args.workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in finished:
                    records.extend(job.result())
                if time.monotonic() - last > 60:
                    # 恢复计算时保留已发布的完整快照，避免已映射位点暂时变回待处理。
                    mapped = {r["site_id"] for r in records if r["structure_status"] == "mapped"}
                    if prior_sites <= mapped:
                        publish(sites, records, False)
                    last = time.monotonic()
        for job in pending:
            records.extend(job.result())
    publish(sites, records, args.archive.stat().st_size == ARCHIVE_BYTES and not args.available_only)


if __name__ == "__main__":
    main()
