import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet


TASKS = ("IDA", "I3S", "5HTP", "CA", "CAA", "CDCA", "DCA", "FA", "LCA")
ROLES = ("donor_backbone", "acceptor_backbone", "donor_sidechain", "acceptor_sidechain")
FEATURES = (
    [f"esm2_{i:03d}" for i in range(320)]
    + ["window_acidic_fraction", "window_basic_fraction", "window_gravy",
       "af_plddt", "sg_sasa_a2", "sidechain_rsasa", "cys_pka"]
    + [f"n_{aa}_12a" for aa in ("asp", "glu", "lys", "arg", "his")]
    + [f"hbond_n_heavy_{radius}" for radius in ("5a", "7p5a")]
    + [f"hbond_{kind}_{role}_{radius}" for radius in ("5a", "7p5a")
       for kind in ("n", "fraction") for role in ROLES]
)


def load_inputs(root):
    base = root / "data_preprocess"
    paths = [base / "cys_embedding/cys_features.parquet", root / "uniprot_data/protein_sequences.tsv"]
    sites = pd.read_parquet(paths[0], columns=["site_id", "sequence_id", "sequence_sha256", *FEATURES])
    sites = sites.set_index("site_id", verify_integrity=True)
    tasks = {}
    for name in TASKS:
        path = base / "exp_ctrl_group/log2fc_data" / f"{name}_ctrl_log2fc.tsv"
        paths.append(path)
        labels = pd.read_csv(path, sep="\t", usecols=["site_id", "detection_status", "training_log2fc"])
        labels = labels.set_index("site_id", verify_integrity=True)
        eligible = labels.training_log2fc.notna()
        target = labels.loc[eligible, "training_log2fc"]
        if (not eligible.equals(labels.detection_status.eq("quantifiable")) or target.empty
                or not np.isfinite(target).all() or not target.index.isin(sites.index).all()):
            raise ValueError(f"Invalid labels or missing site features for {name}")
        tasks[name] = target
    used = pd.concat(tasks.values()).index.unique()
    sites = sites.loc[used].sort_index()
    reference = pd.read_csv(paths[1], sep="\t", usecols=["sequence_id", "protein_id", "sequence"])
    reference = reference.set_index("sequence_id", verify_integrity=True).loc[sorted(sites.sequence_id.unique())]
    digests = reference.sequence.map(lambda seq: hashlib.sha256(seq.encode("ascii")).hexdigest())
    if reference.isna().any().any() or not sites.sequence_sha256.eq(sites.sequence_id.map(digests)).all():
        raise ValueError("Missing protein ID or reference sequence checksum mismatch")
    return sites.drop(columns="sequence_sha256"), tasks, reference, paths


def find_clusters(proteins, audit, work, args):
    fasta = audit / "proteins.fasta"
    records = (SeqRecord(Seq(seq), id=key, description="") for key, seq in proteins.sequence.items())
    SeqIO.write(records, fasta, "fasta")
    hits_path = audit / "mmseqs_hits.tsv"
    fields = ["query", "target", "fident", "qcov", "tcov"]
    cmd = [args.mmseqs, "easy-search", str(fasta), str(fasta), str(hits_path), str(work / "mmseqs"),
           "--search-type", "1", "--min-seq-id", str(args.identity), "-c", str(args.coverage),
           "--cov-mode", "0", "--seq-id-mode", "0", "--alignment-mode", "3", "-s", "7.5",
           "-e", "1000000", "--add-self-matches", "1", "--max-seqs", str(len(proteins)), "--threads", str(args.threads),
           "--format-mode", "4", "--format-output", ",".join(fields)]
    subprocess.run(cmd, check=True)
    hits = pd.read_csv(hits_path, sep="\t", dtype={"query": str, "target": str})
    if list(hits) != fields or not hits[["query", "target"]].isin(proteins.index).all().all():
        raise ValueError("Unexpected MMseqs2 output")
    # 匹配阈值由 MMseqs2 在输出前应用；输出表中的小数可能经过舍入。
    if set(hits.loc[hits["query"].eq(hits.target), "target"]) != set(proteins.index):
        raise ValueError("Some proteins lack a self-match; check MMseqs2 output and input coverage")
    groups = DisjointSet(proteins.index)
    for left, right in hits[["query", "target"]].itertuples(index=False, name=None):
        groups.merge(left, right)
    for _, isoforms in proteins.groupby("protein_id"):
        for key in isoforms.index[1:]:
            groups.merge(isoforms.index[0], key)
    cluster = {key: min(group) for group in groups.subsets() for key in group}
    return pd.Series(cluster, name="cluster_id"), hits, cmd


def assign_partitions(sites, tasks, clusters, args):
    sizes = pd.DataFrame({
        name: sites.loc[target.index, "sequence_id"].map(clusters).value_counts()
        for name, target in tasks.items()
    }).fillna(0).sort_index()
    fractions = np.array([args.test_fraction] + [(1 - args.test_fraction) / args.folds] * args.folds)
    if len(sizes) < len(fractions):
        raise ValueError("Too few protein clusters for this many partitions")
    # 仅用每簇对各任务贡献的位点数平衡划分，不用效应值挑选测试集。
    weights = sizes.to_numpy() / sizes.sum().to_numpy()
    rng = np.random.default_rng(args.seed)
    order = np.lexsort((rng.random(len(weights)), -weights.max(axis=1)))
    loads = np.zeros((len(fractions), len(tasks)))
    bins = np.empty(len(weights), dtype=int)
    for i in order:
        w = weights[i]
        cost = ((2 * loads * w + w ** 2).sum(axis=1) / fractions)
        best = rng.choice(np.flatnonzero(cost == cost.min()))
        bins[i] = best
        loads[best] += w
    if (loads == 0).any():
        raise ValueError("At least one task is empty in a partition")
    return clusters.map(pd.Series(bins, index=sizes.index)).rename("partition")


def export_tables(stage, sites, tasks, proteins, clusters, partition, hits, folds):
    audit = stage / "audit"
    # 0 对应独立测试集，1 至 folds 对应训练集内各验证折。
    left, right = hits["query"].map(partition), hits.target.map(partition)
    checks = {"test_vs_train": int((left.eq(0) != right.eq(0)).sum())}
    for k in range(1, folds + 1):
        checks[f"fold_{k}_vs_other_training_folds"] = int(
            (left.ne(0) & right.ne(0) & (left.eq(k) != right.eq(k))).sum())
    if left.isna().any() or right.isna().any() or any(checks.values()):
        raise ValueError(f"Invalid cross-partition matches: {checks}")
    mapping = proteins[["protein_id"]].join(clusters).join(partition)
    mapping["split"] = np.where(mapping.partition.eq(0), "test", "train")
    mapping["cv_fold"] = mapping.partition.mask(mapping.partition.eq(0)).astype("Int64")
    mapping = mapping.drop(columns="partition")
    def save(frame, path):
        frame.to_csv(path, sep="\t", index=False, na_rep="NA", lineterminator="\n")
    save(mapping.reset_index(), audit / "protein_partitions.tsv")
    stats = []
    for name, target in tasks.items():
        rows = sites.loc[target.index].join(mapping, on="sequence_id", validate="many_to_one")
        rows["training_log2fc"] = target
        rows = rows.reset_index()
        for split, folder in [("train", "training_data"), ("test", "test_data")]:
            part = rows.loc[rows.split.eq(split)]
            cols = ["site_id", "sequence_id", "protein_id", "cluster_id"]
            if split == "train":
                cols.append("cv_fold")
            save(part[[*cols, *FEATURES, "training_log2fc"]], stage / folder / f"{name}_{split}.tsv")
            subsets = [("all", part)]
            if split == "train":
                subsets.extend(part.groupby("cv_fold"))
            for fold, subset in subsets:
                stats.append(dict(metabolite=name, split=split, cv_fold=fold, sites=len(subset),
                                  fraction_of_task=len(subset) / len(target),
                                  sequences=subset.sequence_id.nunique(), clusters=subset.cluster_id.nunique(),
                                  strong_decreases=int(subset.training_log2fc.le(-1).sum())))
    save(pd.DataFrame(stats), audit / "split_summary.tsv")
    return checks


def main():
    project = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Split nine same-batch ABPP tasks by full-length homology.")
    parser.add_argument("--project-root", type=Path, default=project)
    parser.add_argument("--output-dir", type=Path, help="Default: PROJECT/train/sites_pred/data")
    parser.add_argument("--mmseqs", default="mmseqs", help="Path to the MMseqs2 executable")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--identity", type=float, default=0.40)
    parser.add_argument("--coverage", type=float, default=0.80)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (args.threads >= 1 and args.folds >= 2 and args.seed >= 0 and 0 < args.test_fraction < 1
            and 0 < args.coverage <= 1 and 0 < args.identity <= 1):
        parser.error("Invalid split or search parameters")
    exe = shutil.which(args.mmseqs)
    if not exe:
        parser.error("MMseqs2 executable missing; install mmseqs2 or pass --mmseqs PATH")
    args.mmseqs = str(Path(exe).resolve())
    version = subprocess.check_output([args.mmseqs, "version"], text=True).strip()
    root = args.project_root.resolve()
    out = (args.output_dir or root / "train/sites_pred/data").resolve()
    out.mkdir(parents=True, exist_ok=True)
    folders = ("training_data", "test_data", "audit")
    for folder in folders:
        dest = out / folder
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            parser.error(f"Output must be empty: {dest}. Use --output-dir for a new run.")
    sites, tasks, proteins, paths = load_inputs(root)
    print(f"{len(proteins)} sequences; {len(sites)} sites; {sum(map(len, tasks.values()))} labels", flush=True)
    with tempfile.TemporaryDirectory(prefix=".split-", dir=out) as scratch:
        stage = Path(scratch)
        for folder in folders:
            (stage / folder).mkdir()
        audit = stage / "audit"
        clusters, hits, cmd = find_clusters(proteins, audit, stage, args)
        partition = assign_partitions(sites, tasks, clusters, args)
        checks = export_tables(stage, sites, tasks, proteins, clusters, partition, hits, args.folds)
        manifest = dict(mmseqs_version=version, command=cmd, seed=args.seed, folds=args.folds,
                        test_fraction=args.test_fraction, features=FEATURES, identity=args.identity,
                        coverage=args.coverage, fasta="audit/proteins.fasta", hits="audit/mmseqs_hits.tsv",
                        n_sequences=len(proteins), n_clusters=clusters.nunique(),
                        detected_cross_partition_hits=checks,
                        input_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in paths})
        (audit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # 文件齐备后发布；硬链接可防止并发覆盖，发布失败时撤销本次已发布的文件。
        with ExitStack() as rollback:
            for folder in folders:
                (out / folder).mkdir(exist_ok=True)
            files = [p for folder in folders for p in sorted((stage / folder).iterdir())
                     if p.name != "manifest.json"] + [audit / "manifest.json"]
            for src in files:
                dst = out / src.relative_to(stage)
                os.link(src, dst)
                rollback.callback(dst.unlink)
            rollback.pop_all()
    print(f"Split complete: {out}. See audit/split_summary.tsv and audit/manifest.json.")


if __name__ == "__main__":
    main()
