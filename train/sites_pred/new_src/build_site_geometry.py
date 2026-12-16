import argparse
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd

from build_ida_pocket_features import ARCHIVE, ROOT, STRUCTURE_TABLE, compute_structure_pocket, iter_structure_jobs

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from build_ida_context import compute_structure

OUTPUT = ROOT / "data_preprocess/cys_embedding/all_geometry.tsv"


def geometry(job):
    # 两个特征提取器均校验序列、pLDDT 和结构散列，逐位点核对后再合并。
    heavy = compute_structure_pocket(job)
    context = compute_structure(job)
    data = []
    for (site, _, _), p, c in zip(job[-1], heavy, context, strict=True):
        if site != p["site_id"] or site != c["site_id"]:
            raise ValueError(f"结构错位 {site}")
        data.append({**p, **c})
    return data


def main():
    parser = argparse.ArgumentParser(description="按位点提取口袋及局部几何特征")
    parser.add_argument("--structure", type=Path, default=STRUCTURE_TABLE)
    parser.add_argument("--sequences", type=Path, default=ROOT / "uniprot_data/protein_sequences.tsv")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    t = pd.read_table(args.structure)
    if t.empty or t.site_id.isna().any() or not t.site_id.is_unique:
        raise ValueError("结构表为空或 site_id 缺失、重复")
    t[["sequence_id","position"]] = t.site_id.str.rsplit("_C",n=1,expand=True)
    t["position"] = t.position.astype(int)
    seq = pd.read_table(args.sequences, usecols=["sequence_id", "sequence"]).set_index(
        "sequence_id", verify_integrity=True).sequence
    records = []
    with tarfile.open(args.archive, "r:") as archive, ProcessPoolExecutor(args.workers) as pool:
        for i,chunk in enumerate(batched(iter_structure_jobs(archive,t,seq),60)):
            for part in pool.map(geometry, chunk):
                records.extend(part)
            if i%10==0:
                print(i,len(records),flush=True)
    if not records:
        raise ValueError("结构表中没有可映射的位点")
    f = pd.DataFrame(records).set_index("site_id",verify_integrity=True)
    if set(f.index)!=set(t.site_id[t.structure_status.eq("mapped")]):
        raise ValueError("缺少结构特征")
    f = f.reindex(t.site_id)
    if np.isinf(f.to_numpy()).any():
        raise ValueError("几何特征存在无穷值")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(args.output, sep="\t", na_rep="NA", float_format="%.6g", mode="x")


if __name__=="__main__":
    main()
